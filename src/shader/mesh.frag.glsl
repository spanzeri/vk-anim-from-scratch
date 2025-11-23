#version 450

layout (location = 0) in vec3 in_color;
layout (location = 1) in vec3 in_view_pos;
layout (location = 0) out vec4 out_color;

const vec3 light_dir = normalize(vec3(1.0f, 0.5f, -1.0f));
const float ambient = 0.2f;

layout (set = 0, binding = 0) uniform Scene_Info {
	mat4 view;
	mat4 proj;
	mat4 vp;
} si;

void main()
{
	vec3 light_dir_view = normalize((si.view * vec4(light_dir, 0.0f)).xyz);

	// Compute normal using derivatives
    vec3 N = normalize(cross(dFdx(in_view_pos), dFdy(in_view_pos)));
	if (length(N) < 1e-6) N = vec3(0.0f, 0.0f, 1.0f);

	// Compute light direction
	float diff = max(dot(N, light_dir_view), 0.0f);
	vec3 lit_color = in_color * (ambient + (1.0f - ambient) * diff);

	// Set the output color to a solid white color
	out_color = vec4(lit_color, 1.0f);
}

