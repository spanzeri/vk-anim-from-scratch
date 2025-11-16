#version 450

layout (location = 0) in vec3 in_color;
layout (location = 0) out vec4 out_color;

void main()
{
	// Set the output color to a solid white color
	out_color = vec4(in_color, 1.0f);
}

