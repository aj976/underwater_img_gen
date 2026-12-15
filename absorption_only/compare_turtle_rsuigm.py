"""Compare RSUIGM Equation 19 with the saved CVAE + Mitsuba turtle renders."""
import json

import numpy as np
from PIL import Image, ImageDraw

from render_turtle_pilot import OUT, ROOT, to_display

# RGB order is 650, 550, 450 nm. Solonenko & Mobley Tables 5 and 6.
# Use the tabulated Jerlov reference Kd^0 column, alongside published a and b.
COEFFICIENTS = {
    "II": {"a": [0.334, 0.0622, 0.0241], "s": [0.270, 0.358, 0.504],
           "kd": [0.393, 0.0998, 0.0619]},
    "III": {"a": [0.336, 0.0646, 0.0388], "s": [0.737, 0.980, 1.38],
            "kd": [0.431, 0.145, 0.122]},
}


def rsuigm(clean, depth, distance, coefficients):
    """RSUIGM Equations 18–19 with normalized surface irradiance E(0)=1."""
    absorption = np.asarray(coefficients["a"])
    scattering = np.asarray(coefficients["s"])
    beta = absorption + scattering
    irradiance = np.exp(-np.asarray(coefficients["kd"]) * depth)
    direct = clean * irradiance * np.exp(-beta * distance)
    backscatter = (scattering / beta) * irradiance * -np.expm1(-beta * distance)
    return direct + backscatter


def main():
    width, height = 446, 283
    with Image.open(ROOT.parent / "input_image.jpg") as photo:
        rgb = np.asarray(photo.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)) / 255
    clean = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)

    for depth in (5, 10):
        figure = Image.new("RGB", (920, 658), "#f4f5f7")
        draw = ImageDraw.Draw(figure)
        text_color = "#17232e"
        draw.text((10, 10), f"Turtle at nominal depth {depth} m | Viewing distance 1 m", fill=text_color)
        for index, (water_type, coefficients) in enumerate(COEFFICIENTS.items()):
            equation_output = rsuigm(clean, depth, 1, coefficients)
            mitsuba_file = OUT / f"linear_{water_type}_0_{depth}m_1024spp_area.npy"
            mitsuba_output = np.load(mitsuba_file)
            np.save(OUT / f"linear_rsuigm_{water_type}_{depth}m.npy", equation_output)
            y = 32 + index * 310
            for x, label, values in ((10, "RSUIGM Equation 19", equation_output),
                                     (464, "CVAE + Mitsuba", mitsuba_output)):
                draw.text((x, y), f"Type {water_type} | {label}", fill=text_color)
                figure.paste(to_display(values), (x, y + 18))
        figure.save(OUT / f"turtle_rsuigm_vs_cvae_mitsuba_{depth}m.png")

    settings = {
        "equation": "RSUIGM equations 18 and 19 (doi:10.1145/3656473)",
        "coefficients_source": "Solonenko and Mobley (2015), Tables 5 and 6 (doi:10.1364/AO.54.005392). Kd uses the reference Kd^0 column.",
        "rgb_wavelengths_nm": [650, 550, 450],
        "coefficients_per_m": COEFFICIENTS,
        "nominal_depths_m": [5, 10],
        "viewing_distance_m": 1,
        "rsuigm_surface_irradiance": 1,
        "mitsuba": "Saved CVAE draw 0, area light, 1024 samples per pixel, shared RGB scattering [0.153, 0.173, 0.183] per metre.",
        "display": "Shared sRGB encoding, without matching exposure across methods.",
    }
    (OUT / "turtle_rsuigm_comparison_settings.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
