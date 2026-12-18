"""Render batches of three independent wavelengths inside Unreal Editor."""
from array import array
import json
from pathlib import Path

import unreal

ROOT = Path(__file__).resolve().parent / "editor"
SETTINGS = json.loads((ROOT / "settings.json").read_text())
EDIT = unreal.MaterialEditingLibrary
RENDER = unreal.RenderingLibrary


def properties(asset, **values):
    for key, value in values.items():
        asset.set_editor_property(key, value)


def import_textures(tools):
    tasks = []
    for subject in SETTINGS["subjects"]:
        for group in range(10):
            name = f"{subject}_{group:02d}"
            task = unreal.AssetImportTask()
            properties(task, filename=str(ROOT / f"{name}.png"), destination_path="/Game",
                       destination_name=name, automated=True, save=False)
            tasks.append(task)
    tools.import_asset_tasks(tasks)
    textures = {}
    for task in tasks:
        texture, = task.get_objects()
        properties(texture, srgb=False, mip_gen_settings=unreal.TextureMipGenSettings.TMGS_NO_MIPMAPS,
                   compression_settings=unreal.TextureCompressionSettings.TC_EDITOR_ICON)
        textures[task.get_editor_property("destination_name")] = texture
    return textures


def build_material(tools, texture, name):
    material = tools.create_asset(f"Transport_{name}", "/Game", unreal.Material, unreal.MaterialFactoryNew())
    properties(material, shading_model=unreal.MaterialShadingModel.MSM_UNLIT)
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
    custom = EDIT.create_material_expression(material, unreal.MaterialExpressionCustom, 0, 0)
    inputs = []
    for name, _ in args:
        arg = unreal.CustomInput()
        properties(arg, input_name=name)
        inputs.append(arg)
    properties(custom, code=(ROOT / "transport.hlsl").read_text(), inputs=inputs,
               output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3)
    for index, (name, cls) in enumerate(args):
        node = EDIT.create_material_expression(material, cls, -300, 120 * index)
        if name == "Turtle":
            properties(node, texture=texture)
        if name not in ("UV", "Turtle"):
            properties(node, parameter_name=name)
        if not EDIT.connect_material_expressions(node, "", custom, name):
            raise RuntimeError(f"Could not connect {name}")
    if not EDIT.connect_material_property(custom, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR):
        raise RuntimeError("Could not connect spectral output")
    errors = EDIT.recompile_material(material)
    if errors:
        raise RuntimeError("\n".join(errors))
    return material


def main():
    frames = ROOT / "frames_bound"
    frames.mkdir(exist_ok=True)
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    textures = import_textures(tools)
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    w, h = SETTINGS["width"], SETTINGS["height"]
    target = RENDER.create_render_target2d(world, w, h, unreal.TextureRenderTargetFormat.RTF_RGBA16F)
    batches = SETTINGS["batches"]
    for subject in SETTINGS["subjects"]:
        materials = []
        for group in range(10):
            name = f"{subject}_{group:02d}"
            material = build_material(tools, textures[name], name)
            dynamic = unreal.MaterialLibrary.create_dynamic_material_instance(world, material)
            dynamic.set_scalar_parameter_value("G", SETTINGS["g"])
            dynamic.set_scalar_parameter_value("Mode", 4)
            materials.append(dynamic)
        for kind, depth in SETTINGS["rows"]:
            path = frames / f"{subject}_{kind}_{depth:02d}m.rgb32"
            if path.exists() and path.stat().st_size == 30 * w * h * 4:
                continue
            with path.with_suffix(".tmp").open("wb") as stream:
                for group, dynamic in enumerate(materials):
                    dynamic.set_scalar_parameter_value("Depth", depth)
                    for key in ("absorption", "scattering"):
                        values = SETTINGS["optics"][kind][key][group * 3:group * 3 + 3]
                        dynamic.set_vector_parameter_value(key.title(), unreal.LinearColor(*values, 1))
                    totals = [0.] * (w * h * 3)
                    for batch in range(batches):
                        dynamic.set_scalar_parameter_value("Batch", group * batches + batch)
                        RENDER.draw_material_to_render_target(world, target, dynamic)
                        pixels = RENDER.read_render_target_raw(world, target, False)
                        if len(pixels) != w * h:
                            raise RuntimeError("Unexpected render target size")
                        values = (value for pixel in pixels for value in (pixel.r, pixel.g, pixel.b))
                        totals = [old + new for old, new in zip(totals, values)]
                    if min(totals) < 0 or max(totals) <= 0:
                        raise RuntimeError(f"Invalid frame {path.name}, group {group}")
                    array("f", (value / batches for value in totals)).tofile(stream)
            path.with_suffix(".tmp").replace(path)
            unreal.log(f"Saved spectral frame {path.name}")


main()
