#!/usr/bin/env python3
"""
UMesh Info Tool - Python port of the C++ umeshInfo utility

This script reads UMesh binary files and displays detailed information about their contents,
including vertex counts, element counts, bounds, and attributes. Can also convert to VTU format.

Usage: python umesh_info.py <input.umesh> [-o output.vtu]
"""

import sys
import struct
import argparse
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
from pathlib import Path

try:
    import pyvista as pv
    PYVISTA_AVAILABLE = True
except ImportError:
    PYVISTA_AVAILABLE = False
    print("Warning: PyVista not available. VTU export will be disabled.", file=sys.stderr)

# Magic numbers from the C++ code
BUM_MAGIC = 0x234235568
BUM_MAGIC_OLD = 0x234235567
BUM_MAGIC_566 = 0x234235566

@dataclass
class Attribute:
    """Represents a mesh attribute (like per-vertex scalars)"""
    name: str = ""
    values: List[float] = None
    value_range: Tuple[float, float] = (float('inf'), float('-inf'))
    
    def __post_init__(self):
        if self.values is None:
            self.values = []
    
    def finalize(self):
        """Compute the value range for this attribute"""
        if self.values:
            self.value_range = (min(self.values), max(self.values))

@dataclass
class Vec3f:
    """3D vector of floats"""
    x: float
    y: float
    z: float
    
    def __str__(self):
        return f"({self.x:.6f}, {self.y:.6f}, {self.z:.6f})"

@dataclass
class Box3f:
    """3D bounding box"""
    lower: Vec3f
    upper: Vec3f
    
    def __init__(self):
        self.lower = Vec3f(float('inf'), float('inf'), float('inf'))
        self.upper = Vec3f(float('-inf'), float('-inf'), float('-inf'))
    
    def extend(self, point: Vec3f):
        """Extend the bounding box to include the given point"""
        self.lower.x = min(self.lower.x, point.x)
        self.lower.y = min(self.lower.y, point.y)
        self.lower.z = min(self.lower.z, point.z)
        self.upper.x = max(self.upper.x, point.x)
        self.upper.y = max(self.upper.y, point.y)
        self.upper.z = max(self.upper.z, point.z)
    
    def is_empty(self) -> bool:
        """Check if the bounding box is empty"""
        return (self.lower.x > self.upper.x or 
                self.lower.y > self.upper.y or 
                self.lower.z > self.upper.z)
    
    def __str__(self):
        if self.is_empty():
            return "empty"
        return f"[{self.lower} - {self.upper}]"

class UMesh:
    """Python equivalent of the C++ UMesh class"""
    
    def __init__(self):
        # Vertices and attributes
        self.vertices: List[Vec3f] = []
        self.attributes: List[Attribute] = []
        self.per_vertex: Optional[Attribute] = None
        self.vertex_tags: List[int] = []
        
        # Surface elements
        self.triangles: List[Tuple[int, int, int]] = []
        self.quads: List[Tuple[int, int, int, int]] = []
        
        # Volume elements
        self.tets: List[Tuple[int, int, int, int]] = []
        self.pyrs: List[Tuple[int, int, int, int, int]] = []
        self.wedges: List[Tuple[int, int, int, int, int, int]] = []
        self.hexes: List[Tuple[int, int, int, int, int, int, int, int]] = []
        
        # Grids
        self.grids: List[Any] = []
        self.grid_scalars: List[float] = []
        self.grids_scalar_range: Tuple[float, float] = (float('inf'), float('-inf'))
        
        # Computed properties
        self.bounds = Box3f()
    
    def read_from_stream(self, file_handle):
        """Read UMesh data from a binary file stream"""
        # Read magic number
        magic = struct.unpack('<Q', file_handle.read(8))[0]
        
        has_grids = True
        if magic == BUM_MAGIC_566:
            self._read_566_format(file_handle)
            return
        elif magic == BUM_MAGIC_OLD:
            has_grids = False
        elif magic != BUM_MAGIC:
            raise ValueError(f"Invalid magic number in UMesh file: 0x{magic:x}")
        
        # Read vertices
        self._read_vector_vec3f(file_handle, self.vertices, "vertices")
        
        # Read per-vertex attributes
        num_per_vertex_attrs = struct.unpack('<Q', file_handle.read(8))[0]
        for _ in range(num_per_vertex_attrs):
            attr = Attribute()
            attr.name = self._read_string(file_handle)
            self._read_vector_float(file_handle, attr.values, "scalars")
            attr.finalize()
            self.attributes.append(attr)
        
        if self.attributes:
            self.per_vertex = self.attributes[0]
        
        # Read per-element attributes (currently expected to be 0)
        num_per_element_attrs = struct.unpack('<Q', file_handle.read(8))[0]
        if num_per_element_attrs != 0:
            raise NotImplementedError("Per-element attributes not yet supported")
        
        # Read surface elements
        self._read_vector_vec3i(file_handle, self.triangles, "triangles")
        self._read_vector_vec4i(file_handle, self.quads, "quads")
        
        # Read volume elements
        self._read_vector_vec4i(file_handle, self.tets, "tets")
        self._read_vector_pyr(file_handle, self.pyrs, "pyramids")
        self._read_vector_wedge(file_handle, self.wedges, "wedges")
        self._read_vector_hex(file_handle, self.hexes, "hexes")
        
        # Read grids if present
        if has_grids:
            self._read_vector_grid(file_handle, self.grids, "grids")
            self._read_vector_float(file_handle, self.grid_scalars, "grid_scalars")
        
        # Try to read vertex tags (optional)
        try:
            if file_handle.read(1):  # Check if more data exists
                file_handle.seek(-1, 1)  # Go back one byte
                self._read_vector_int(file_handle, self.vertex_tags, "vertex_tags")
        except:
            pass  # Vertex tags are optional
        
        self.finalize()
    
    def _read_566_format(self, file_handle):
        """Read the older 566 format"""
        # Read vertices
        self._read_vector_vec3f(file_handle, self.vertices, "vertices")
        
        # In 566 format, always expect 1 per-vertex attribute
        if True:  # numPerVertexAttributes = 1 in the old format
            attr = Attribute()
            # In 566 format, name was not stored
            attr.name = "scalars"
            self._read_vector_float(file_handle, attr.values, "scalars")
            attr.finalize()
            self.attributes.append(attr)
        
        if self.attributes:
            self.per_vertex = self.attributes[0]
        
        # Read surface elements
        self._read_vector_vec3i(file_handle, self.triangles, "triangles")
        self._read_vector_vec4i(file_handle, self.quads, "quads")
        
        # Read volume elements
        self._read_vector_vec4i(file_handle, self.tets, "tets")
        self._read_vector_pyr(file_handle, self.pyrs, "pyramids")
        self._read_vector_wedge(file_handle, self.wedges, "wedges")
        self._read_vector_hex(file_handle, self.hexes, "hexes")
        
        # Try to read vertex tags (optional)
        try:
            if file_handle.read(1):  # Check if more data exists
                file_handle.seek(-1, 1)  # Go back one byte
                self._read_vector_int(file_handle, self.vertex_tags, "vertex_tags")
        except:
            pass
        
        self.finalize()
    
    def _read_string(self, file_handle) -> str:
        """Read a string from the file"""
        size = struct.unpack('<i', file_handle.read(4))[0]
        return file_handle.read(size).decode('utf-8')
    
    def _read_vector_vec3f(self, file_handle, target_list: List[Vec3f], name: str):
        """Read a vector of Vec3f from the file"""
        size = struct.unpack('<Q', file_handle.read(8))[0]
        target_list.clear()
        for _ in range(size):
            x, y, z = struct.unpack('<fff', file_handle.read(12))
            target_list.append(Vec3f(x, y, z))
    
    def _read_vector_float(self, file_handle, target_list: List[float], name: str):
        """Read a vector of floats from the file"""
        size = struct.unpack('<Q', file_handle.read(8))[0]
        target_list.clear()
        for _ in range(size):
            value = struct.unpack('<f', file_handle.read(4))[0]
            target_list.append(value)
    
    def _read_vector_int(self, file_handle, target_list: List[int], name: str):
        """Read a vector of ints from the file"""
        size = struct.unpack('<Q', file_handle.read(8))[0]
        target_list.clear()
        for _ in range(size):
            value = struct.unpack('<i', file_handle.read(4))[0]
            target_list.append(value)
    
    def _read_vector_vec3i(self, file_handle, target_list: List[Tuple[int, int, int]], name: str):
        """Read a vector of 3-tuples of ints from the file"""
        size = struct.unpack('<Q', file_handle.read(8))[0]
        target_list.clear()
        for _ in range(size):
            a, b, c = struct.unpack('<iii', file_handle.read(12))
            target_list.append((a, b, c))
    
    def _read_vector_vec4i(self, file_handle, target_list: List[Tuple[int, int, int, int]], name: str):
        """Read a vector of 4-tuples of ints from the file"""
        size = struct.unpack('<Q', file_handle.read(8))[0]
        target_list.clear()
        for _ in range(size):
            a, b, c, d = struct.unpack('<iiii', file_handle.read(16))
            target_list.append((a, b, c, d))
    
    def _read_vector_pyr(self, file_handle, target_list: List[Tuple[int, int, int, int, int]], name: str):
        """Read a vector of pyramids (5-tuples of ints) from the file"""
        size = struct.unpack('<Q', file_handle.read(8))[0]
        target_list.clear()
        for _ in range(size):
            a, b, c, d, e = struct.unpack('<iiiii', file_handle.read(20))
            target_list.append((a, b, c, d, e))
    
    def _read_vector_wedge(self, file_handle, target_list: List[Tuple[int, int, int, int, int, int]], name: str):
        """Read a vector of wedges (6-tuples of ints) from the file"""
        size = struct.unpack('<Q', file_handle.read(8))[0]
        target_list.clear()
        for _ in range(size):
            a, b, c, d, e, f = struct.unpack('<iiiiii', file_handle.read(24))
            target_list.append((a, b, c, d, e, f))
    
    def _read_vector_hex(self, file_handle, target_list: List[Tuple[int, int, int, int, int, int, int, int]], name: str):
        """Read a vector of hexes (8-tuples of ints) from the file"""
        size = struct.unpack('<Q', file_handle.read(8))[0]
        target_list.clear()
        for _ in range(size):
            a, b, c, d, e, f, g, h = struct.unpack('<iiiiiiii', file_handle.read(32))
            target_list.append((a, b, c, d, e, f, g, h))
    
    def _read_vector_grid(self, file_handle, target_list: List[Any], name: str):
        """Read a vector of grids from the file (simplified for now)"""
        size = struct.unpack('<Q', file_handle.read(8))[0]
        target_list.clear()
        # For now, just skip grid data - would need full grid structure definition
        for _ in range(size):
            # Skip grid data for now - this would need the full Grid structure
            # from the C++ code to implement properly
            pass
    
    def finalize(self):
        """Compute bounds and finalize attributes"""
        # Compute bounding box
        self.bounds = Box3f()
        for vertex in self.vertices:
            self.bounds.extend(vertex)
        
        # Finalize attributes
        if self.per_vertex:
            self.per_vertex.finalize()
        
        for attr in self.attributes:
            attr.finalize()
        
        # Compute grid scalar range if we have grid scalars
        if self.grid_scalars:
            self.grids_scalar_range = (min(self.grid_scalars), max(self.grid_scalars))
    
    def get_value_range(self) -> Tuple[float, float]:
        """Get the value range of the primary per-vertex attribute"""
        if self.per_vertex:
            return self.per_vertex.value_range
        return (0.0, 0.0)
    
    def size(self) -> int:
        """Get total number of elements"""
        return (len(self.triangles) + len(self.quads) + len(self.tets) + 
                len(self.pyrs) + len(self.wedges) + len(self.hexes) + len(self.grids))
    
    def pretty_number(self, num: int) -> str:
        """Format a number with commas for readability"""
        return f"{num:,}"
    
    def to_pyvista_mesh(self) -> Optional[pv.UnstructuredGrid]:
        """Convert UMesh to PyVista UnstructuredGrid for VTU export"""
        if not PYVISTA_AVAILABLE:
            raise RuntimeError("PyVista is required for VTU export but is not available")
        
        if not self.vertices:
            raise ValueError("No vertices in mesh")
        
        # Convert vertices to numpy array
        points = np.array([[v.x, v.y, v.z] for v in self.vertices], dtype=np.float32)
        
        # Prepare cells and cell types
        cells = []
        cell_types = []
        
        # Add triangles (VTK_TRIANGLE = 5)
        for tri in self.triangles:
            cells.extend([3, tri[0], tri[1], tri[2]])
            cell_types.append(5)
        
        # Add quads (VTK_QUAD = 9)
        for quad in self.quads:
            cells.extend([4, quad[0], quad[1], quad[2], quad[3]])
            cell_types.append(9)
        
        # Add tetrahedra (VTK_TETRA = 10)
        for tet in self.tets:
            cells.extend([4, tet[0], tet[1], tet[2], tet[3]])
            cell_types.append(10)
        
        # Add pyramids (VTK_PYRAMID = 14)
        for pyr in self.pyrs:
            cells.extend([5, pyr[0], pyr[1], pyr[2], pyr[3], pyr[4]])
            cell_types.append(14)
        
        # Add wedges/prisms (VTK_WEDGE = 13)
        for wedge in self.wedges:
            cells.extend([6, wedge[0], wedge[1], wedge[2], wedge[3], wedge[4], wedge[5]])
            cell_types.append(13)
        
        # Add hexahedra (VTK_HEXAHEDRON = 12)
        for hex_elem in self.hexes:
            cells.extend([8, hex_elem[0], hex_elem[1], hex_elem[2], hex_elem[3], 
                         hex_elem[4], hex_elem[5], hex_elem[6], hex_elem[7]])
            cell_types.append(12)
        
        if not cells:
            raise ValueError("No cells found in mesh")
        
        # Create PyVista mesh
        mesh = pv.UnstructuredGrid(cells, cell_types, points)
        
        # Add per-vertex attributes
        if self.per_vertex and self.per_vertex.values:
            attr_name = self.per_vertex.name if self.per_vertex.name else "scalars"
            # Ensure we have the right number of values
            if len(self.per_vertex.values) == len(self.vertices):
                mesh.point_data[attr_name] = np.array(self.per_vertex.values, dtype=np.float32)
        
        # Add other attributes
        for attr in self.attributes:
            if attr != self.per_vertex and attr.values:
                if len(attr.values) == len(self.vertices):
                    attr_name = attr.name if attr.name else f"attribute_{id(attr)}"
                    mesh.point_data[attr_name] = np.array(attr.values, dtype=np.float32)
        
        # Add vertex tags if available
        if self.vertex_tags and len(self.vertex_tags) == len(self.vertices):
            mesh.point_data["vertex_tags"] = np.array(self.vertex_tags, dtype=np.int32)
        
        return mesh
    
    def save_vtu(self, filename: str):
        """Save mesh as VTU file using PyVista"""
        if not PYVISTA_AVAILABLE:
            raise RuntimeError("PyVista is required for VTU export but is not available")
        
        mesh = self.to_pyvista_mesh()
        mesh.save(filename)
        print(f"Saved VTU file: {filename}")
    
    def to_string(self, compact: bool = False) -> str:
        """Generate a string representation of the mesh info"""
        if compact:
            result = "UMesh("
            result += f"#verts={self.pretty_number(len(self.vertices))}"
            
            if self.triangles:
                result += f",#tris={self.pretty_number(len(self.triangles))}"
            if self.quads:
                result += f",#quads={self.pretty_number(len(self.quads))}"
            if self.tets:
                result += f",#tets={self.pretty_number(len(self.tets))}"
            if self.pyrs:
                result += f",#pyrs={self.pretty_number(len(self.pyrs))}"
            if self.wedges:
                result += f",#wedges={self.pretty_number(len(self.wedges))}"
            if self.hexes:
                result += f",#hexes={self.pretty_number(len(self.hexes))}"
            if self.grids:
                result += f",#grids={self.pretty_number(len(self.grids))}"
                result += f" (with {self.pretty_number(len(self.grid_scalars))} grid scalars)"
            
            if self.per_vertex:
                result += f",scalars=yes(name='{self.per_vertex.name}')"
            else:
                result += ",scalars=no"
            
            result += f"total attributes: {len(self.attributes)} ("
            for i, attr in enumerate(self.attributes):
                if i > 0:
                    result += ","
                result += f"'{attr.name}'"
            result += ")"
            
            if self.vertex_tags:
                result += ",tags=yes"
            else:
                result += ",tags=no"
            
            result += ")"
        else:
            result = f"#verts : {self.pretty_number(len(self.vertices))}\n"
            result += f"#tris  : {self.pretty_number(len(self.triangles))}\n"
            result += f"#quads : {self.pretty_number(len(self.quads))}\n"
            result += f"#tets  : {self.pretty_number(len(self.tets))}\n"
            result += f"#pyrs  : {self.pretty_number(len(self.pyrs))}\n"
            result += f"#wedges: {self.pretty_number(len(self.wedges))}\n"
            result += f"#hexes : {self.pretty_number(len(self.hexes))}\n"
            result += f"#grids : {self.pretty_number(len(self.grids))}"
            result += f" (with {self.pretty_number(len(self.grid_scalars))} grid scalars)\n"
            
            if not self.bounds.is_empty():
                result += f"bounds : {self.bounds}\n"
            
            if self.per_vertex:
                value_range = self.get_value_range()
                if value_range[0] > value_range[1]:
                    result += "values : yes (range not yet computed)\n"
                else:
                    result += f"values : [{value_range[0]:.6f} - {value_range[1]:.6f}]\n"
            else:
                result += "values : <none>\n"
            
            result += f"tags : {'yes' if self.vertex_tags else 'no'}\n"
            result += f"total attributes: {len(self.attributes)} ("
            for i, attr in enumerate(self.attributes):
                if i > 0:
                    result += ","
                result += f"'{attr.name}'"
            result += ")"
        
        return result

def load_binary_umesh(filename: str) -> UMesh:
    """Load a UMesh from a binary file"""
    mesh = UMesh()
    
    try:
        with open(filename, 'rb') as f:
            mesh.read_from_stream(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Could not open file: {filename}")
    except Exception as e:
        raise RuntimeError(f"Error reading UMesh file: {e}")
    
    return mesh

def usage(error: str = ""):
    """Print usage information and exit"""
    if error:
        print(f"\nError: {error}\n", file=sys.stderr)
    
    print("Usage: python umesh_info.py <input.umesh> [-o output.vtu]")
    print()
    print("Display detailed information about a UMesh binary file, including:")
    print("  - Vertex and element counts")
    print("  - Bounding box information")
    print("  - Attribute information")
    print("  - Value ranges")
    print()
    print("Options:")
    print("  -o, --output FILE    Export mesh to VTU format (requires PyVista)")
    print("  -h, --help          Show this help message")
    print()
    if not PYVISTA_AVAILABLE:
        print("Note: PyVista is not available. Install with 'pip install pyvista' for VTU export.")
    sys.exit(1 if error else 0)

def main():
    """Main function - equivalent to the C++ main function"""
    parser = argparse.ArgumentParser(
        description="Display information about UMesh binary files and optionally convert to VTU",
        add_help=False  # We'll handle help ourselves to match C++ behavior
    )
    
    parser.add_argument('input_file', nargs='?', help='Input UMesh file')
    parser.add_argument('-o', '--output', help='Output VTU file (requires PyVista)')
    parser.add_argument('-h', '--help', action='store_true', help='Show this help message')
    
    try:
        args = parser.parse_args()
    except SystemExit:
        usage("Invalid command line arguments")
    
    if args.help:
        usage()
    
    if not args.input_file:
        usage("No input file specified")
    
    input_file = Path(args.input_file)
    if not input_file.exists():
        usage(f"Input file does not exist: {input_file}")
    
    # Check if VTU output is requested but PyVista is not available
    if args.output and not PYVISTA_AVAILABLE:
        usage("VTU export requested but PyVista is not available. Install with 'pip install pyvista'")
    
    print(f"Loading umesh from {input_file}")
    
    try:
        mesh = load_binary_umesh(str(input_file))
        print("UMesh info:")
        print(mesh.to_string(compact=False))
        
        # Save VTU if requested
        if args.output:
            print(f"\nConverting to VTU format...")
            mesh.save_vtu(args.output)
            
            # Show some conversion statistics
            pv_mesh = mesh.to_pyvista_mesh()
            print(f"Conversion summary:")
            print(f"  Points: {pv_mesh.n_points:,}")
            print(f"  Cells: {pv_mesh.n_cells:,}")
            print(f"  Point data arrays: {len(pv_mesh.point_data)}")
            if pv_mesh.point_data:
                for name in pv_mesh.point_data.keys():
                    array = pv_mesh.point_data[name]
                    print(f"    {name}: {array.min():.6f} to {array.max():.6f}")
            
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()