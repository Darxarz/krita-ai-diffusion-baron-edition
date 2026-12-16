import pytest
from PyQt6.QtNetwork import QNetworkReply

from ai_diffusion.backend.api import (
    CheckpointInput,
    ConditioningInput,
    ControlInput,
    ExtentInput,
    ImageInput,
    InpaintMode,
    InpaintParams,
    SamplingInput,
    WorkflowInput,
    WorkflowKind,
)
from ai_diffusion.backend.comfy_client import ComfyClient, JobInfo, seedream_error_message
from ai_diffusion.backend.comfy_workflow import ComfyObjectInfo
from ai_diffusion.backend.network import NetworkError
from ai_diffusion.backend.orchestrion_client import (
    _is_seedream,
    estimate_prompt,
    request_error_message,
)
from ai_diffusion.backend.resources import Arch, ControlMode, ResourceKind
from ai_diffusion.backend.workflow import create, seedream_size
from ai_diffusion.files import FileFormat
from ai_diffusion.image import Bounds, Extent, Image

model = "seedream-5.5"


def seedream_nodes():
    return ComfyObjectInfo({
        "BaronSeedream": {
            "input": {
                "required": {
                    "prompt": ["STRING", {"multiline": True}],
                    "width": ["INT", {"min": 256, "max": 4096, "step": 8}],
                    "height": ["INT", {"min": 256, "max": 4096, "step": 8}],
                    "seed": ["INT", {}],
                    "model": [[model]],
                }
            }
        },
    })


def seedream_client():
    client = ComfyClient("http://localhost:8188")
    client._refresh_models(seedream_nodes(), {}, {})
    return client


def test_seedream_discovered_from_node():
    client = seedream_client()
    info = client.models.checkpoints[model]
    assert info.arch is Arch.seedream and info.format is FileFormat.diffusion
    missing = client._check_workload(Arch.seedream)
    assert not [m for m in missing if m.arch is Arch.seedream]
    assert not [m for m in missing if m.kind is ResourceKind.checkpoint]


def test_seedream_absent_without_node():
    client = ComfyClient("http://localhost:8188")
    client._refresh_models(ComfyObjectInfo({}), {}, {})
    assert not any(cp.arch is Arch.seedream for cp in client.models.checkpoints.values())


@pytest.mark.parametrize(
    "extent,expected",
    [
        (Extent(1024, 680), Extent(1024, 680)),
        (Extent(1023, 681), Extent(1024, 680)),
        (Extent(100, 50), Extent(512, 256)),
        (Extent(8192, 4096), Extent(4096, 2048)),
        (Extent(300, 6000), Extent(256, 4096)),
    ],
)
def test_seedream_size(extent, expected):
    assert seedream_size(extent) == expected


def work_input(kind: WorkflowKind, extent: Extent | None = None, **kwargs):
    extent = extent or Extent(1024, 680)
    images = ImageInput.from_extent(extent)
    if kind is not WorkflowKind.generate:
        images.initial_image = Image.create(extent)
    return WorkflowInput(
        kind,
        images=images,
        models=CheckpointInput(model, Arch.seedream),
        sampling=SamplingInput("euler", "normal", 1.0, 1, seed=42),
        **kwargs,
    )


def find(graph: dict, class_type: str):
    return [(id, node) for id, node in graph.items() if node["class_type"] == class_type]


def test_seedream_generate_graph():
    client = seedream_client()
    work = work_input(
        WorkflowKind.generate,
        conditioning=ConditioningInput("a fox in snow", "blurry", style="watercolor"),
    )
    graph = create(work, client.models).root
    [(seedream_id, node)] = find(graph, "BaronSeedream")
    inputs = node["inputs"]
    assert inputs["prompt"] == "a fox in snow, watercolor"
    assert (inputs["width"], inputs["height"], inputs["seed"]) == (1024, 680, 42)
    assert inputs["model"] == model
    assert not any(key.startswith("image_") for key in inputs)
    [(_, save)] = find(graph, "ETN_SaveImageCache")
    assert save["inputs"]["images"] == [seedream_id, 0]
    assert not find(graph, "KSampler") and not find(graph, "SamplerCustomAdvanced")


def test_seedream_edit_uses_canvas_and_references():
    client = seedream_client()
    reference = Image.create(Extent(300, 200))
    cond = ConditioningInput("make it night", edit_reference=True, style="ignored in edit")
    cond.control = [ControlInput(ControlMode.reference, reference)]
    work = work_input(WorkflowKind.refine, conditioning=cond)
    graph = create(work, client.models).root
    [(_, node)] = find(graph, "BaronSeedream")
    inputs = node["inputs"]
    assert inputs["prompt"] == "make it night"
    loaders = dict(find(graph, "ETN_LoadImageCache"))
    for key in ("image_1", "image_2"):
        source, output = inputs[key]
        assert source in loaders and output == 0
    assert inputs["image_1"] != inputs["image_2"]


def test_seedream_inpaint_composites_mask():
    client = seedream_client()
    extent = Extent(1024, 1024)
    work = work_input(
        WorkflowKind.inpaint,
        extent=extent,
        conditioning=ConditioningInput("a red hat"),
        inpaint=InpaintParams(InpaintMode.fill, Bounds(256, 256, 512, 512)),
    )
    work.images.hires_mask = Image.create(extent)  # type: ignore
    graph = create(work, client.models).root
    [(seedream_id, node)] = find(graph, "BaronSeedream")
    assert (node["inputs"]["width"], node["inputs"]["height"]) == (1024, 1024)
    [(_, crop)] = find(graph, "ImageCrop")
    assert crop["inputs"]["image"] == [seedream_id, 0]
    assert find(graph, "CropMask")


def test_seedream_requires_prompt():
    client = seedream_client()
    work = work_input(WorkflowKind.generate, conditioning=ConditioningInput("   "))
    with pytest.raises(ValueError):
        create(work, client.models)


def test_seedream_rejects_tiled_upscale():
    client = seedream_client()
    work = work_input(WorkflowKind.upscale_tiled, conditioning=ConditioningInput("x"))
    work.images.extent = ExtentInput(  # type: ignore
        Extent(512, 512), Extent(1024, 1024), Extent(512, 512), Extent(1024, 1024)
    )
    with pytest.raises(ValueError):
        create(work, client.models)


def test_seedream_error_message():
    raw = "Image with ID Seedream: The request was flagged by moderation — not found in cache."
    message = seedream_error_message(raw)
    assert message.endswith("The request was flagged by moderation")
    assert seedream_error_message("CUDA out of memory") == "CUDA out of memory"


def network_error(status: int, data: dict):
    code = QNetworkReply.NetworkError.ContentAccessDenied
    return NetworkError(code, "error", "https://example/prompt", status, data)


def test_request_error_messages():
    assert "58" in (
        request_error_message(network_error(402, {"required": 58, "balance": 10})) or ""
    )
    assert request_error_message(network_error(400, {"code": "seedream_invalid", "error": "x"}))
    assert request_error_message(network_error(400, {"code": "PROMPT_SAFETY_REWRITE_REQUIRED"}))
    assert request_error_message(network_error(503, {"code": "seedream_unavailable"}))
    assert request_error_message(network_error(500, {"error": "boom"})) is None


def test_seedream_quote_graph():
    cond = ConditioningInput("make it night", edit_reference=True)
    cond.control = [ControlInput(ControlMode.reference, Image.create(Extent(64, 64)))]
    work = work_input(WorkflowKind.refine, conditioning=cond)
    graph = estimate_prompt(work)
    [(_, node)] = find(graph, "BaronSeedream")
    assert (node["inputs"]["width"], node["inputs"]["height"]) == (1024, 680)
    loaders = dict(find(graph, "ETN_LoadImageCache"))
    assert len(loaders) == 2
    assert node["inputs"]["image_1"][0] in loaders and node["inputs"]["image_2"][0] in loaders
    assert "make it night" not in str(graph)  # prompts are not sent for a price estimate


def test_seedream_job_detection():
    job = JobInfo("1", work_input(WorkflowKind.generate, conditioning=ConditioningInput("x")))
    assert _is_seedream(job)
    other = JobInfo("2", WorkflowInput(WorkflowKind.generate))
    assert not _is_seedream(other)


def test_copied_settings_get_own_device_id(tmp_path):
    import json

    from ai_diffusion.util import _copy_user_settings

    source = tmp_path / "krita5"
    source.mkdir()
    settings = {"orchestrion_device_id": "krita-shared", "orchestrion_url": "https://x"}
    (source / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    _copy_user_settings(source, tmp_path / "krita6")
    copied = json.loads((tmp_path / "krita6" / "settings.json").read_text(encoding="utf-8"))
    assert "orchestrion_device_id" not in copied
    assert copied["orchestrion_url"] == "https://x"


def test_seedream_style_visible_when_builtins_hidden(tmp_path):
    from ai_diffusion.style import Styles

    styles = Styles(Styles.default_builtin_folder, tmp_path)
    names = [s.filepath.name for s in styles.filtered(show_builtin=False)]
    assert names == ["seedream.json"]


def test_seedream_quality_in_graph_and_quote():
    client = seedream_client()
    work = work_input(WorkflowKind.generate, conditioning=ConditioningInput("a fox"))
    [(_, node)] = find(create(work, client.models).root, "BaronSeedream")
    assert node["inputs"]["quality"] == "1.5K"  # default tier

    work = work_input(WorkflowKind.generate, conditioning=ConditioningInput("a fox"))
    assert work.models is not None
    work.models.seedream_quality = "4K"
    [(_, node)] = find(create(work, client.models).root, "BaronSeedream")
    assert node["inputs"]["quality"] == "4K"
    [(_, quote)] = find(estimate_prompt(work), "BaronSeedream")
    assert quote["inputs"]["quality"] == "4K"
