#include "parser.h"
#include "helpers/helpers.h"

namespace nsfem::parser {
std::size_t local_node_count(ElementType type) {
  switch (type) {
    case ElementType::Line2:
      return 2;
    case ElementType::Line3:
      return 3;
    case ElementType::Triangle3:
      return 3;
    case ElementType::Triangle6:
      return 6;
    default:
      return 0;
  }
}

ElementType get_element_type(std::size_t gmsh_type) {
  switch (gmsh_type) {
      // 2-node line
    case 1:
      return ElementType::Line2;
      //   3-node triangle
    case 2:
      return ElementType::Triangle3;
      //   3-node second order line
    case 8:
      return ElementType::Line3;
      //   6-node second order triangle
    case 9:
      return ElementType::Triangle6;
      //   9-node third order incomplete triangle
    case 20:
      return ElementType::Triangle9;
      //   10-node third order triangle
    case 21:
      return ElementType::Triangle10;
      //   12-node fourth order incomplete triangle
    case 22:
      return ElementType::Triangle12;
      //   15-node fourth order complete triangle
    case 23:
      return ElementType::Triangle15;
      //   21-node fifth order complete triangle
    case 25:
      return ElementType::Triangle21;

    default:
      throw std::invalid_argument("Unsupported gmsh element type: " +
                                  std::to_string(gmsh_type));
  }
}

void read_block_header(std::ifstream& file, SectionHeader& h) {
  file >> h.num_blocks >> h.num_objects >> h.min_tag >> h.max_tag;
}

void read_entity_block_header(std::ifstream& file, EntitySectionHeader& e) {
  file >> e.num_points >> e.num_curves >> e.num_surfaces >> e.num_volumes;
}

std::map<PhysicalGroupKey, std::string> read_physical_names(
    std::ifstream& file) {
  int num_groups{};
  file >> num_groups;

  std::map<PhysicalGroupKey, std::string> pgs;

  for (int i = 0; i < num_groups; i++) {
    int dim{}, tag{};
    std::string name{};

    file >> dim >> tag >> name;

    // .msh stores the names surrounded by quotes
    name = strip_quotes(name);

    pgs[{dim, tag}] = name;
  }

  return pgs;
}

Mesh read_mesh(const std::string& filename) {
  std::ifstream file(filename);

  if (!file.is_open()) {
    throw std::runtime_error("Could not open " + filename);
  }

  Mesh mesh;
  std::map<int, std::size_t> node_index{};
  std::string line{};

  EntitySectionHeader entities_header{};
  EntityPhysicalTags entities{};
  std::map<PhysicalGroupKey, std::string> physical_groups;

  // $PhysicalNames and $Entities must be read before parsing elements.
  while (std::getline(file, line)) {
    if (line == "$PhysicalNames") {
      physical_groups = read_physical_names(file);
    } else if (line == "$Entities") {
      read_entity_block_header(file, entities_header);
      entities = read_entities(file, entities_header);
      break;
    }
  }

  mesh.physical_groups = physical_groups;

  while (std::getline(file, line)) {
    if (line == "$Nodes") {
      SectionHeader nodes_header;
      read_block_header(file, nodes_header);
      read_nodes(file, mesh, node_index, nodes_header);
    } else if (line == "$Elements") {
      SectionHeader elements_header;
      read_block_header(file, elements_header);
      read_elements(file, mesh, node_index, elements_header, entities);
      break;  // nothing after $Elements matters here
    }
  }

  file.close();
  return mesh;
}

EntityPhysicalTags read_entities(std::ifstream& file, EntitySectionHeader& eh) {
  EntityPhysicalTags entities{};

  // points
  for (int p = 0; p < eh.num_points; p++) {
    int tag{};
    double x{}, y{}, z{};
    int num_phys{};

    file >> tag >> x >> y >> z >> num_phys;

    std::vector<int> phys_tags(num_phys);

    for (int j = 0; j < num_phys; j++) {
      file >> phys_tags[j];
    }

    entities.points[tag] = phys_tags;
  }

  // curves, surfaces, volumes

  auto read_high_dimensional = [&](auto& map, int count) {
    for (int i = 0; i < count; i++) {
      int tag{};

      double xmin{}, ymin{}, zmin{};
      double xmax{}, ymax{}, zmax{};

      int num_phys{};

      file >> tag >> xmin >> ymin >> zmin >> xmax >> ymax >> zmax >> num_phys;

      std::vector<int> phys_tags(num_phys);

      for (int j = 0; j < num_phys; j++) {
        file >> phys_tags[j];
      }

      map[tag] = phys_tags;

      // skip bounding entities
      int num_bounding{};

      file >> num_bounding;

      int dummy{};

      for (int j = 0; j < num_bounding; j++) {
        file >> dummy;
      }
    }
  };

  read_high_dimensional(entities.curves, eh.num_curves);
  read_high_dimensional(entities.surfaces, eh.num_surfaces);
  read_high_dimensional(entities.volumes, eh.num_volumes);

  return entities;
}

std::vector<int> get_physical_tags(const EntityPhysicalTags& entities,
                                   int dim,
                                   int tag) {
  switch (dim) {
    case 0:
      return entities.points.at(tag);

    case 1:
      return entities.curves.at(tag);

    case 2:
      return entities.surfaces.at(tag);

    case 3:
      return entities.volumes.at(tag);
  }

  throw std::runtime_error("Invalid dimension");
}

void read_nodes(std::ifstream& file,
                Mesh& mesh,
                std::map<int, std::size_t>& node_index,
                SectionHeader& nh) {
  // reserve memory for storing the nodes
  mesh.nodes.reserve(nh.num_objects);

  for (int i = 0; i < nh.num_blocks; i++) {
    int entity_dim{}, entity_tag{}, parametric{}, num_bnodes{};

    // read the header for the block
    file >> entity_dim >> entity_tag >> parametric >> num_bnodes;

    // read node tags into temporary buffer
    std::vector<int> tags(num_bnodes);
    for (int tag = 0; tag < num_bnodes; tag++) {
      file >> tags[tag];
    }

    // read node coordinates and pair them with the tags
    for (int coord = 0; coord < num_bnodes; coord++) {
      Node n{};
      n.tag = tags[coord];
      file >> n.x >> n.y >> n.z;

      node_index[n.tag] = mesh.nodes.size();

      mesh.nodes.push_back(n);
    }
  }
}

void read_elements(std::ifstream& file,
                   Mesh& mesh,
                   std::map<int, std::size_t>& node_index,
                   SectionHeader& eh,
                   const EntityPhysicalTags& entities) {
  // reserve memory for storing the elements
  mesh.elements.reserve(eh.num_objects);
  mesh.triangle_elements.reserve(eh.num_objects);

  for (int i = 0; i < eh.num_blocks; i++) {
    int entity_dim{}, entity_tag{}, element_type{}, num_belements{};
    // read the header for the block
    file >> entity_dim >> entity_tag >> element_type >> num_belements;

    // read element data
    for (int element = 0; element < num_belements; element++) {
      Element el{};

      file >> el.element_tag;
      el.dim = entity_dim;
      el.type = get_element_type(element_type);
      el.physical_tags = get_physical_tags(entities, entity_dim, entity_tag);

      std::size_t n_nodes = local_node_count(el.type);

      // loop through nodes
      for (std::size_t i = 0; i < n_nodes; i++) {
        int node_tag;
        file >> node_tag;
        // node position in mesh
        // note this is not the same as its tag!
        int node_pos = node_index.at(node_tag);
        el.node_ids.push_back(node_pos);  // tag -> position
      }

      mesh.elements.push_back(el);

      if (is_triangle_type(el.type))
        mesh.triangle_elements.push_back(el);
    }
  }
}

void print_mesh(const Mesh& mesh) {
  std::cout << "\nNodes\n";
  std::cout << "-----\n";

  for (auto& n : mesh.nodes) {
    std::cout << n.tag << ": " << n.x << " " << n.y << " " << n.z << "\n";
  }

  std::cout << "\nPhysical groups:\n";

  for (const auto& [pg_key, pg_name] : mesh.physical_groups) {
    std::cout << "tag = " << pg_key.second << ", dim = " << pg_key.first
              << ", name = " << pg_name << '\n';
  }

  std::cout << "\nElements\n";
  std::cout << "--------\n";

  int line2_count{}, line3_count{}, triangle3_count{}, triangle6_count{};

  for (const auto& e : mesh.elements) {
    switch (e.type) {
      case ElementType::Line2:
        line2_count += 1;
        break;

      case ElementType::Line3:
        line3_count += 1;
        break;

      case ElementType::Triangle3:
        triangle3_count += 1;
        break;

      case ElementType::Triangle6:
        triangle6_count += 1;
        break;

      default:
        throw std::runtime_error(
            "Error - attempted to parse element with unknown type");
    }

    std::cout << "Element " << e.element_tag << "\n";

    std::cout << "dim = " << e.dim << "\n";

    for (auto pt : e.physical_tags)
      std::cout << "physical = " << pt << "\n";

    std::cout << "nodes: ";

    for (auto id : e.node_ids)
      std::cout << id << " ";

    std::cout << "\n";
    std::cout << "physical tags: ";

    for (int tag : e.physical_tags) {
      std::cout << "    physical tag = " << tag
                << ", name = " << mesh.physical_groups.at({e.dim, tag}) << '\n';
    }
  }

  std::cout << "Element counts: " << '\n';
  std::cout << "Line2: " << line2_count << '\n';
  std::cout << "Line3: " << line3_count << '\n';
  std::cout << "Triangle3: " << triangle3_count << '\n';
  std::cout << "Triangle6: " << triangle6_count << '\n';

  std::cout << "\n\n";
}

}  // namespace nsfem::parser
