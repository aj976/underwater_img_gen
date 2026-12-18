"""Measure scattering contributions for the existing Type III, 10 m pilot."""
import json
from pathlib import Path

import mitsuba as mi
import numpy as np

from run_rgb_control import rgb, scene


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PILOT = RESULTS / "pilot"
STEM = "Type_III_10m_draw0"
UNREAL = Path("D:/UnrealTurtle/TurtleOptics/pilot_results") / f"{STEM}.rgb32"
Y = [0.2126, 0.7152, 0.0722]


def measure(frame):
    y = frame @ Y
    return {
        "mean_luminance": float(y.mean()),
        "shell_luminance": float(y[52:69, 65:97].mean()),
        "sand_luminance": float(y[105:121, 183:206].mean()),
    }


def integrate_pixel(x, y, dry, extinction, scattering, zenith, azimuth, steps):
    """Evaluate the shader's two light terms independently for a target pixel."""
    height, width = dry.shape[:2]
    ray = np.array([(2 * (x + 0.5) / width - 1) * 0.40402623,
                    (1 - 2 * (y + 0.5) / height) * 0.40402623 * height / width, -1])
    ray /= np.linalg.norm(ray)
    distance = -1 / ray[2]
    target_y = ray[1] * distance
    mu = np.repeat((np.arange(zenith) + 0.5) / zenith, azimuth)
    phi = np.tile((np.arange(azimuth) + 0.5) * 2 * np.pi / azimuth, zenith)
    horizontal = np.sqrt(1 - mu**2)
    toward_sky = np.stack((horizontal * np.cos(phi), mu, horizontal * np.sin(phi)), axis=-1)
    weights = toward_sky[:, 2].clip(0)
    direct = dry[y, x] * np.average(
        np.exp(-((10 - target_y) / mu + distance)[:, None] * extinction),
        weights=weights, axis=0,
    )
    travel = (np.arange(steps) + 0.5) * distance / steps
    position = np.array([0, -10, 1]) + travel[:, None] * ray
    light_range = -position[None, :, 1] / mu[:, None]
    intercept = position[None, :, :] + light_range[:, :, None] * toward_sky[:, None, :]
    blocker_range = -position[None, :, 2] / toward_sky[:, None, 2]
    blocker_xy = (position[None, :, :2] + blocker_range[:, :, None] *
                  toward_sky[:, None, :2] + [0, 10])
    blocked = ((blocker_range > 0) & (blocker_range < light_range) &
               (np.abs(blocker_xy) <= [0.4, 0.253]).all(axis=-1))
    visible = ~blocked & (np.abs(intercept[:, :, [0, 2]]) <= 100).all(axis=-1)
    g = 0.9
    phase = (1 - g**2) / (4 * np.pi * (1 + g**2 - 2 * g * (toward_sky @ ray))**1.5)
    transmittance = np.exp(-(light_range + travel)[:, :, None] * extinction)
    haze = (transmittance * (phase[:, None] * visible)[:, :, None]).sum(axis=(0, 1))
    haze *= np.array([2.378, 1.898, 1.816]) * scattering * (2 * np.pi / len(mu)) * (distance / steps)
    return direct + haze


def main():
    mi.set_variant("scalar_rgb")
    manifest = json.loads((RESULTS / "matched_water_draws.json").read_text(encoding="utf-8"))
    sample = next(s for s in manifest["draws"] if s["type"] == "III" and s["draw"] == 0)
    absorption = np.array(sample["absorption_rgb_per_m"])
    scattering = np.array(sample["scattering_rgb_per_m"])
    extinction = absorption + scattering
    desc = scene(sample["absorption_nm"], sample["absorption_per_m"], 10,
                 surface_depth=True, describe_only=True)
    desc["water"]["sigma_t"] = rgb(extinction)
    desc["sky"]["radiance"] = rgb([2.378, 1.898, 1.816])

    def render(depth, scattering_scale):
        # Preserve extinction while changing the weight of each scattering event.
        desc["integrator"]["max_depth"] = depth
        desc["integrator"]["rr_depth"] = 8
        desc["water"]["albedo"] = rgb(scattering_scale * scattering / extinction)
        return np.array(mi.render(mi.load_dict(desc), spp=manifest["mitsuba_spp"],
                                  seed=manifest["mitsuba_seed"]), dtype=np.float64)

    direct = render(3, 0)
    single_bounce = render(2, 1)
    half = render(3, 0.5)
    both_bounces = render(3, 1)
    # At depth 3, the image is quadratic in this scale. The linear term
    # keeps exactly one volume event, including paths that touch the turtle.
    first_order = 4 * half - both_bounces - 3 * direct
    frames = {
        "mitsuba_direct": direct,
        "mitsuba_direct_plus_single_bounce": single_bounce,
        "mitsuba_direct_plus_all_first_order": direct + first_order,
        "mitsuba_depth_3": both_bounces,
        "mitsuba_existing_depth_8": np.load(RESULTS / "mitsuba_rgb" / f"{STEM}.npy"),
        "unreal_existing": np.fromfile(UNREAL, dtype="<f4").reshape(
            manifest["height"], manifest["width"], 3),
    }
    dry = np.fromfile(UNREAL.with_name("Unreal_unattenuated.rgb32"), dtype="<f4").reshape(
        manifest["height"], manifest["width"], 3)
    quadrature = []
    for x, y in ((81, 60), (112, 71), (194, 113)):
        baseline = integrate_pixel(x, y, dry, extinction, scattering, 12, 24, 48)
        refined = integrate_pixel(x, y, dry, extinction, scattering, 48, 96, 192)
        quadrature.append({
            "pixel_xy": [x, y],
            "unreal_luminance": float(frames["unreal_existing"][y, x] @ Y),
            "baseline_cpu_luminance": float(baseline @ Y),
            "refined_cpu_luminance": float(refined @ Y),
        })
    diagnostic = {
        "case": STEM,
        "spp": manifest["mitsuba_spp"],
        "extinction_rgb_per_m": extinction.tolist(),
        "scattering_rgb_per_m": scattering.tolist(),
        "measurements": {name: measure(frame) for name, frame in frames.items()},
        "pixel_quadrature_check": quadrature,
    }
    output = json.dumps(diagnostic, indent=2)
    (PILOT / "type_iii_10m_scattering_diagnostic.json").write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
