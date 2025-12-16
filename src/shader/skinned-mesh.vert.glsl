#version 450

layout (location = 0) in vec3 in_position;
layout (location = 1) in vec3 in_color;
layout (location = 2) in uvec4 in_bone_ids;
layout (location = 3) in vec4 in_bone_weights;

layout (push_constant) uniform Skinned_Push_Constants {
	mat4 model;
	uint joints_offset;
} pc;

layout (set = 0, binding = 0) uniform Scene_Info {
	mat4 view;
	mat4 proj;
	mat4 vp;
} si;

layout (set = 1, binding = 0) readonly buffer Bones { mat4 m[]; } bones;

layout (location = 0) out vec3 out_color;
layout (location = 1) out vec3 out_view_pos;

void main()
{
	vec4 skinned_pos =
		(bones.m[in_bone_ids.x] * vec4(in_position, 1.0)) * in_bone_weights.x +
		(bones.m[in_bone_ids.y] * vec4(in_position, 1.0)) * in_bone_weights.y +
		(bones.m[in_bone_ids.z] * vec4(in_position, 1.0)) * in_bone_weights.z +
		(bones.m[in_bone_ids.w] * vec4(in_position, 1.0)) * in_bone_weights.w;

	vec4 view_pos = si.view * pc.model * vec4(skinned_pos.xyz, 1.0f);

	out_view_pos = view_pos.xyz;

	gl_Position = si.proj * view_pos;
	out_color = in_color;
}

