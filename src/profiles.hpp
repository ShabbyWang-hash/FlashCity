#pragma once
#include "core.hpp"
#include <sstream>

// A profile expands into ordinary command-line flags. All user flags have
// priority and run.json preserves both the original and expanded commands.
#include "recipes.hpp"

inline void usage(std::ostream& f){
    f<<R"(FlashCity | Training-free PatchMatch stereo and sparse surface fusion

  flashcity SCENE NEW_DIRECTORY [--preset NAME] [OPTIONS]
  flashcity --preset NAME --input SCENE --out NEW_DIRECTORY [OPTIONS]
  flashcity --profiles

  city         GauU normalized city model, images_3.4175, every ninth held out
  outdoor      Tanks and Temples, original images, all calibrated views
  object       DTU, RGB from PNG, all views
  survey       ETH3D, original JPEGs, all views
  large        MatrixCity, calibrated PNGs, all views, 816 MP photo budget
  manual       Low-level controls only (default if using --input without --preset)

  --images FOLDER       Image directory relative to SCENE
  --hold N              Hold out indices 0, N, 2N, ... by increasing image ID
                        Use 0 to include all views
  --zmin D --zmax D     Depth range factors, scaled by camera spread
  --voxel D --trunc D   Cell and truncation factors, scaled by ray spread
  --photo-mp N          Total image budget in megapixels (raw-full inputs)
  --threads N           Host decode workers
  --inspect             Write the training view list and graph without using CUDA

Use a new or empty output directory. The default positional preset is city.
All presets use one RGB algorithm. No masks, category labels or training.
See README.md for input conventions, scale, evaluation and limitations.
)";
}
inline vector<string> expand(int argc,char** argv,string& name) {
    bool positional=argc>1 && argv[1][0]!='-';
    vector<string> args;
    if(positional){
        require(argc>=3 && argv[2][0]!='-',"Provide SCENE and NEW_DIRECTORY, or use --help");
        args={"--input",argv[1],"--out",argv[2]};
    }
    name=positional?"city":"manual";
    bool found=false;
    for(int i=positional?3:1;i<argc;++i) {
        if(string(argv[i])=="--preset"){
            require(i+1<argc&&!found,"Specify exactly one preset name after --preset");
            name=argv[++i];found=true;
        }else args.emplace_back(argv[i]);
    }
    auto it=profiles().find(name);
    require(it!=profiles().end(),"Unknown preset '"+name+"'. Use --profiles.");
    vector<string> out{argv[0]};
    std::istringstream input(it->second);
    string token;
    while(input>>token)out.push_back(token);
    out.insert(out.end(),args.begin(),args.end());
    return out;
}
