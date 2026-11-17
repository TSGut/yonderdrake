// Unstructured tetrahedra on [-1.5, 1.5]^3 for test_caputo_wismer_pml.py.
// gmsh -3 -format msh2 pml-box-3d.geo -o pml-box-3d.msh
SetFactory("OpenCASCADE");
Box(1) = {-1.5, -1.5, -1.5, 3, 3, 3};
Physical Volume(1) = {1};
Physical Surface(10) = {1, 2, 3, 4, 5, 6};
Mesh.MeshSizeMin = 0.5; Mesh.MeshSizeMax = 0.5;
