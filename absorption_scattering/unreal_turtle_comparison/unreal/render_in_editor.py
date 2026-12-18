"""Run with UnrealEditor-Cmd and -ExecutePythonScript. Outputs linear float RGB."""
from array import array
import json
import math
import os
from pathlib import Path

import unreal


ROOT = Path(__file__).resolve().parent
PILOT = os.environ.get("TURTLE_OPTICS_PILOT") == "1"
RESULTS = ROOT / ("pilot_results" if PILOT else "results")
MULTIPLE = os.environ.get("TURTLE_OPTICS_MULTIPLE") == "1"
if MULTIPLE:
    if not PILOT:
        raise RuntimeError("Multiple scattering is only enabled for the pilot")
    RESULTS = ROOT / "pilot_multiple_results"
MANIFEST = json.loads((ROOT / "matched_water_draws.json").read_text(encoding="utf-8"))
EDIT = unreal.MaterialEditingLibrary
RENDER = unreal.RenderingLibrary


def set_properties(asset, **properties):
    for key, value in properties.items():
        asset.set_editor_property(key, value)


def load_texture(tools):
    texture = unreal.load_asset("/Game/TurtleInput")
    if texture is None:
        task = unreal.AssetImportTask()
        set_properties(task, filename=str(ROOT / "input_image.jpg"), destination_path="/Game",
                       destination_name="TurtleInput", automated=True, save=False)
        tools.import_asset_tasks([task])
        assets = task.get_objects()
        if len(assets) != 1 or not isinstance(assets[0], unreal.Texture2D):
            raise RuntimeError("Turtle texture import failed")
        texture = assets[0]
    set_properties(texture, srgb=True, mip_gen_settings=unreal.TextureMipGenSettings.TMGS_NO_MIPMAPS,
                   compression_settings=unreal.TextureCompressionSettings.TC_EDITOR_ICON)
    return texture


def build_material(tools, texture):
    material = unreal.load_asset("/Game/TurtleOptics")
    if material is None:
        material = tools.create_asset("TurtleOptics", "/Game", unreal.Material, unreal.MaterialFactoryNew())
    else:
        EDIT.delete_all_material_expressions(material)
    set_properties(material, shading_model=unreal.MaterialShadingModel.MSM_UNLIT)
    expression = EDIT.create_material_expression
    custom = expression(material, unreal.MaterialExpressionCustom, 0, 0)
    args = [
        ("UV", unreal.MaterialExpressionTextureCoordinate),
        ("Turtle", unreal.MaterialExpressionTextureObject),
        ("Absorption", unreal.MaterialExpressionVectorParameter),
        ("Scattering", unreal.MaterialExpressionVectorParameter),
        ("Depth", unreal.MaterialExpressionScalarParameter),
        ("G", unreal.MaterialExpressionScalarParameter),
        ("Mode", unreal.MaterialExpressionScalarParameter),
        ("Batch", unreal.MaterialExpressionScalarParameter),
    ]
    set_properties(custom, code=(ROOT / "turtle_optics.hlsl").read_text(encoding="utf-8"),
                   output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3)
    inputs = []
    for name, _ in args:
        item = unreal.CustomInput()
        item.set_editor_property("input_name", name)
        inputs.append(item)
    custom.set_editor_property("inputs", inputs)
    for i, (name, node_class) in enumerate(args):
        node = expression(material, node_class, -300, 120 * i)
        if name == "Turtle":
            node.set_editor_property("texture", texture)
        if i >= 2:
            node.set_editor_property("parameter_name", name)
        if not EDIT.connect_material_expressions(node, "", custom, name):
            raise RuntimeError(f"Could not wire {name}")
    if not EDIT.connect_material_property(custom, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR):
        raise RuntimeError("Could not wire shader output")
    errors = EDIT.recompile_material(material)
    if errors:
        raise RuntimeError("\n".join(errors))
    return material


def main():
    RESULTS.mkdir(exist_ok=True)
    width, height = MANIFEST["width"], MANIFEST["height"]
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    material = build_material(tools, load_texture(tools))
    dynamic = unreal.MaterialLibrary.create_dynamic_material_instance(world, material)
    render_target = RENDER.create_render_target2d(world, width, height,
                                                 unreal.TextureRenderTargetFormat.RTF_RGBA16F)

    def render(depth, absorption, scattering, mode, batch=0):
        for name, values in (("Absorption", absorption), ("Scattering", scattering)):
            dynamic.set_vector_parameter_value(name, unreal.LinearColor(*values, 1.0))
        for name, value in (("Depth", depth), ("G", MANIFEST["g"]), ("Mode", mode), ("Batch", batch)):
            dynamic.set_scalar_parameter_value(name, value)
        RENDER.clear_render_target2d(world, render_target, unreal.LinearColor(-1, -1, -1, 1))
        RENDER.draw_material_to_render_target(world, render_target, dynamic)
        pixels = RENDER.read_render_target_raw(world, render_target, False)
        if pixels is None or len(pixels) != width * height:
            raise RuntimeError("Render target did not return the expected frame size")
        return array("f", (value for pixel in pixels for value in (pixel.r, pixel.g, pixel.b)))

    def render_multiple(depth, absorption, scattering, batches):
        total = [0.0] * (width * height * 3)
        means = []
        for batch in range(batches):
            pixels = render(depth, absorption, scattering, 4, batch)
            total = [previous + current for previous, current in zip(total, pixels)]
            luminance = sum(0.2126 * r + 0.7152 * g + 0.0722 * b
                            for r, g, b in zip(pixels[::3], pixels[1::3], pixels[2::3]))
            means.append(luminance / (width * height))
        return array("f", (value / batches for value in total)), means

    absorption = (0.04, 0.11, 0.32)
    zero = (0, 0, 0)
    calibration = []
    for length in (1, 5, 10):
        for mode in (1, 2):
            actual = list(render(length, absorption, zero, mode)[:3])
            transmission = [math.exp(-a * length) for a in absorption]
            expected = transmission if mode == 1 else [(1 - t) / a for a, t in zip(absorption, transmission)]
            error = max(abs(a - e) / e for a, e in zip(actual, expected))
            calibration.append(dict(length_m=length, mode=mode, actual=actual, expected=expected,
                                    max_relative_error=error))
    (RESULTS / "unreal_calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    if any(not c["max_relative_error"] <= 0.004 for c in calibration):
        raise RuntimeError("Unreal render target failed the numeric calibration")
    with (RESULTS / "Unreal_unattenuated.rgb32").open("wb") as f:
        dry = render_multiple(5, zero, zero, 4)[0] if MULTIPLE else render(5, zero, zero, 3)
        dry.tofile(f)
    for depth in MANIFEST["depths_m"]:
        for sample in MANIFEST["draws"]:
            if PILOT and sample["draw"] != 0:
                continue
            name = f"Type_{sample['type']}_{depth:02d}m_draw{sample['draw']}"
            absorption = sample["absorption_rgb_per_m"]
            scattering = sample["scattering_rgb_per_m"]
            if MULTIPLE:
                values, means = render_multiple(depth, absorption, scattering, 16)
                metadata = {"paths_per_pixel_per_channel": 2048, "batch_mean_luminances": means}
                (RESULTS / f"{name}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            else:
                values = render(depth, absorption, scattering, 0)
            if min(values) < 0 or not math.isfinite(sum(values)) or max(values) <= 0:
                raise RuntimeError(f"Invalid render for {name}")
            with (RESULTS / f"{name}.rgb32").open("wb") as f:
                values.tofile(f)
            unreal.log(f"Saved {name}")


main()
