#version 450

layout (location = 0) in vec3 in_position;
layout (location = 1) in vec3 in_color;

layout (push_constant) uniform Push_Constants {
	mat4 model;
} pc;

layout (location = 0) out vec3 out_color;
layout (location = 1) out vec3 out_view_pos;

layout (set = 0, binding = 0) uniform Scene_Info {
	mat4 view;
	mat4 proj;
	mat4 vp;
} si;

void main()
{
	vec4 view_pos = si.view * pc.model * vec4(in_position, 1.0f);
	out_view_pos = view_pos.xyz;

	gl_Position = si.proj * view_pos;
	out_color = in_color;
}

