#pragma once
#include "device.cuh"

struct Vertex {V p;unsigned char r,g,b,pad;};
static_assert(sizeof(Vertex)==16);
struct Face {int a,b,c;};
#pragma pack(push,1)
struct PlyVertex {V p;unsigned char r,g,b;};
struct PlyFace {unsigned char n;int a,b,c;};
#pragma pack(pop)
static_assert(sizeof(PlyVertex)==15 && sizeof(PlyFace)==13);
void refine_mesh(Gpu<Vertex>&,Gpu<Face>&,const Options&,Record&);
