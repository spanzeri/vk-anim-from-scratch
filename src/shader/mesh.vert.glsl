#version 450

layout (location = 0) in vec3 in_position;
layout (location = 1) in vec3 in_color;

layout (location = 0) out vec3 out_color;

layout (set = 0, binding = 0) uniform Scene_Info {
	mat4 view;
	mat4 proj;
	mat4 vp;
} si;

void main()
{
	gl_Position = si.vp * vec4(in_position, 1.0f);
	out_color = in_color;
}
