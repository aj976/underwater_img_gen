// A full-frame flat-target render. Local coordinates use metres, +Y up and +Z toward camera.
const float pi = 3.141592653589793;
float3 extinction = Absorption + Scattering;
if (Mode > 0.5 && Mode < 1.5)
    return exp(-extinction * Depth);
if (Mode > 1.5 && Mode < 2.5)
{
    float3 result = 0;
    for (int i = 0; i < 48; ++i)
        result += exp(-extinction * (i + 0.5) * Depth / 48.0);
    return result * Depth / 48.0;
}

const float halfAngle = 0.40402623; // tan(44 degrees / 2)
const float aspect = 224.0 / 142.0;
float2 film = (UV - 0.5) * float2(2, -2);
float3 view = normalize(float3(film.x * halfAngle, film.y * halfAngle / aspect, -1));
float targetRange = -1.0 / view.z;
float2 targetPoint = targetRange * view.xy;
bool targetHit = all(abs(targetPoint) <= float2(0.4, 0.253));
float surfaceRange = view.y > 0 ? Depth / max(1e-6, view.y) : 1e8;
float wallRange = min(101.0 / -view.z, 100.0 / max(abs(view.x), 1e-6));
float bottomRange = view.y < 0 ? (100.0 - Depth) / max(-view.y, 1e-6) : 1e8;
float blackRange = min(wallRange, bottomRange);
float range = targetHit ? targetRange : min(surfaceRange, blackRange);

float2 textureUV = saturate(targetPoint / float2(0.8, -0.506) + 0.5);
float3 reflectance = Texture2DSampleLevel(Turtle, TurtleSampler, textureUV, 0).rgb;
const float3 sky = float3(1.189, 0.949, 0.908) * 2.0;
if (Mode > 3.5)
{
    struct Random
    {
        float next(inout uint state)
        {
            state = state * 747796405u + 2891336453u;
            uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
            return ((word >> 8u) + 0.5) / 16777216.0;
        }
    };
    Random random;
    uint2 pixel = uint2(UV * float2(224, 142));
    float3 color = 0;
    [unroll] for (int channel = 0; channel < 3; ++channel)
    {
        uint state = (pixel.x + 224u * pixel.y + 1u) * 1597334677u
                   ^ (uint(Batch) + 1u) * 3812015801u ^ uint(channel + 1) * 2891336453u;
        float sigma = max(extinction[channel], 1e-8);
        float albedo = Scattering[channel] / sigma;
        float sum = 0;
        [loop] for (int sampleIndex = 0; sampleIndex < 128; ++sampleIndex)
        {
            float3 origin = float3(0, -Depth, 1);
            float3 direction = view;
            float throughput = 1;
            [loop] for (int bounce = 0; bounce <= 7; ++bounce)
            {
                // Find the next boundary of the finite water box or flat turtle.
                float skyDistance = direction.y > 1e-7 ? -origin.y / direction.y : 1e9;
                float bottom = direction.y < -1e-7 ? (-100 - origin.y) / direction.y : 1e9;
                float sideX = abs(direction.x) > 1e-7 ?
                    (sign(direction.x) * 100 - origin.x) / direction.x : 1e9;
                float sideZ = abs(direction.z) > 1e-7 ?
                    (sign(direction.z) * 100 - origin.z) / direction.z : 1e9;
                float boundary = min(min(sideX, sideZ), min(skyDistance, bottom));
                float plane = abs(direction.z) > 1e-7 ? -origin.z / direction.z : -1;
                float2 local = (origin + plane * direction).xy + float2(0, Depth);
                bool hitsTurtle = plane > 1e-5 && plane < boundary
                    && all(abs(local) <= float2(0.4, 0.253));
                if (hitsTurtle)
                    boundary = plane;
                // Score the unscattered sky connection once for this segment.
                if (!hitsTurtle && boundary == skyDistance)
                    sum += throughput * exp(-sigma * skyDistance);
                if (bounce == 7)
                    break;

                float freeFlight = -log(max(1e-7, 1 - random.next(state))) / sigma;
                float angle = 2 * pi * random.next(state);
                float u = random.next(state);
                float3 axis;
                float cosine;
                if (freeFlight < boundary)
                {
                    origin += freeFlight * direction;
                    throughput *= albedo;
                    axis = direction;
                    float hg = (1 - G * G) / (1 - G + 2 * G * u);
                    cosine = abs(G) < 1e-4 ? 2 * u - 1 :
                        clamp((1 + G * G - hg * hg) / (2 * G), -1, 1);
                }
                else if (hitsTurtle)
                {
                    float2 uv = saturate(local / float2(0.8, -0.506) + 0.5);
                    float3 textureValue = Texture2DSampleLevel(Turtle, TurtleSampler, uv, 0).rgb;
                    throughput *= textureValue[channel];
                    axis = float3(0, 0, direction.z < 0 ? 1 : -1);
                    origin += plane * direction + 1e-5 * axis;
                    cosine = sqrt(u);
                }
                else
                    break;
                if (throughput < 1e-8)
                    break;
                float3 tangent = normalize(cross(abs(axis.z) < 0.9 ? float3(0, 0, 1) :
                    float3(0, 1, 0), axis));
                float3 bitangent = cross(axis, tangent);
                float sine = sqrt(max(0, 1 - cosine * cosine));
                direction = cosine * axis + sine * (cos(angle) * tangent + sin(angle) * bitangent);
            }
        }
        color[channel] = sky[channel] * sum / 128.0;
    }
    return color;
}
float3 surfaceLight = 0;
float3 haze = 0;
float stepLength = range / 48.0;
float3 toCamera = -view;
for (int m = 0; m < 12; ++m)
{
    float cosineZenith = (m + 0.5) / 12.0;
    float horizontal = sqrt(1 - cosineZenith * cosineZenith);
    for (int j = 0; j < 24; ++j)
    {
        float azimuth = (j + 0.5) * 2 * pi / 24;
        float3 toSurface = float3(horizontal * cos(azimuth), cosineZenith, horizontal * sin(azimuth));
        float3 incoming = exp(-extinction * ((Depth - targetPoint.y) / cosineZenith));
        if (targetHit)
            surfaceLight += incoming * max(0.0, toSurface.z);
        if (Mode > 2.5)
            continue;
        float mu = dot(-toSurface, toCamera);
        float phaseBase = max(1e-6, 1 + G * G - 2 * G * mu);
        float phase = (1 - G * G) / (4 * pi * phaseBase * sqrt(phaseBase));
        for (int k = 0; k < 48; ++k)
        {
            float travel = (k + 0.5) * stepLength;
            float3 scatterPosition = float3(0, -Depth, 1) + travel * view;
            float lightRange = max(0.0, -scatterPosition.y) / cosineZenith;
            float3 intercept = scatterPosition + lightRange * toSurface;
            if (max(abs(intercept.x), abs(intercept.z)) > 100)
                continue;
            if (scatterPosition.z > 0 && toSurface.z < -1e-6)
            {
                float blockerRange = -scatterPosition.z / toSurface.z;
                float2 blocker = scatterPosition.xy + blockerRange * toSurface.xy + float2(0, Depth);
                if (blockerRange < lightRange && all(abs(blocker) <= float2(0.4, 0.253)))
                    continue;
            }
            haze += exp(-extinction * (lightRange + travel)) * phase;
        }
    }
}
float angularWeight = 2 * pi / (12 * 24);
float3 boundaryLight = 0;
if (targetHit)
    boundaryLight = reflectance * surfaceLight * angularWeight / pi;
else if (surfaceRange < blackRange)
    boundaryLight = 1;
return sky * (boundaryLight * exp(-extinction * range) + haze * Scattering * angularWeight * stepLength);
