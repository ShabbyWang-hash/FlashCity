#pragma once
#include "core.hpp"
#include "profiles.hpp"
#include <iomanip>
#include <sstream>

inline string quoted_json(const string& text){
    std::ostringstream out;
    out<<'"';
    for(unsigned char ch:text){
        if(ch=='"'||ch=='\\')out<<'\\'<<char(ch);
        else if(ch<32)out<<"\\u"<<std::hex<<std::setfill('0')<<std::setw(4)<<unsigned(ch);
        else out<<char(ch);
    }
    out<<'"';return out.str();
}
inline void validate_paths(const fs::path& out){
    require(!out.empty(),"Provide an output directory");
    fs::create_directories(out);
    for(auto const& entry:fs::directory_iterator(out)){
        bool log=entry.path().filename()=="process.log"&&!entry.is_symlink()&&entry.is_regular_file();
        require(log,"Run exists. Choose a new or empty --out.");
    }
}
// Guard two simultaneous invocations targeting the same empty output.
struct OutputGuard {
    fs::path lock;
    explicit OutputGuard(const fs::path& out) : lock(out/".twinscape-active"){
        validate_paths(out);
        require(fs::create_directory(lock),"Run exists. Choose a different --out.");
    }
    ~OutputGuard(){std::error_code e;fs::remove(lock,e);}
};
inline void validate_extra(const Options& o){
    require(o.input.empty()||fs::exists(o.input/"sparse"/"0"),"Expected sparse/0 under "+o.input.string());
    require(!o.images.empty()&&!fs::path(o.images).is_absolute(),"--images must be a relative subdirectory");
    for(auto& part:fs::path(o.images))require(part!="..","--images must be inside the scene");
    require(o.evidence.empty() || (o.replay.empty()&&!o.dump_depth&&!o.complete&&!o.smooth),
        "Cached controls lack confidence values and cannot use plane replay or completion");
    require(!o.save_stereo || (!o.inspect && o.from_gs.empty()),"Stereo output requires reconstruction");
    require(o.from_gs.empty() || (o.evidence.empty() && o.replay.empty() && !o.inspect && (!o.export_gs||o.retune||o.chart) && !o.dump_depth),
        "--from-gs only accepts mesh extraction");
    require(o.window>0.f && o.contrast>=0.f && o.parallax>0.f && o.refine>=0.f && o.photo>=0.f &&
        o.votes<=o.ncheck && o.retain_votes>=0 && (!o.retain || o.retain_votes<=o.ncheck),"Invalid matching thresholds");
    require(o.consensus>=0 && o.geo_gain>=0.f && o.local>=0 && o.local<=4 && o.footprint>=0 && o.footprint<=3 &&
        o.smooth>=0 && o.complete>=0 && o.fill_weight>=0.f && o.gravity>=0,"Invalid refinement parameters");
    require(o.voxel>=1.e-9f && o.pitch>=1.e-9f && o.splat_trunc>0.f &&
        o.tail>=1.f,"Invalid truncation distances or scale");
    require(o.gs_weight>=0.f && o.field_gain>=0.f && o.field_min>=0.f && o.field_alpha>=0.f && o.coherence>=0.f &&
        o.corners>=0 && o.corners<=8 && o.support>=0 && o.min_component>=0 && o.relax>=-256 && o.relax<=256 &&
        o.seed_weight>=-1 && o.confidence>=0.f && o.adapt>-.99f,"Invalid Gaussian field options");
    require(o.photo_fit>=0 && o.photo_reg>0.f && o.photo_radius>0.f && o.photo_tilt>=0.f,
        "Invalid photometric refinement parameters");
    require(o.radiance>=0 && o.angles>=0 && o.observations>=0 && o.noisefloor>0 &&
        ((!o.radiance && !o.angles && !o.observations) || o.photo_fit>0),
        "Photometric reliability needs --photo-fit, nonnegative weights and a positive noise floor");
    require(!o.photo_fit || (o.color || (o.evidence.empty() && o.replay.empty())),
        "Photometric refinement needs decoded images");
    require(!o.fast_png || o.color,"--fast-png requires RGB output");
    require(o.writers>=0 && o.writers<=32 && o.packet_kb>=0 && o.packet_kb<=65536 &&
            (!o.mapped_output || o.writers>0),"Use 1..32 writers for mapped output and packets up to 65536 KiB");
    require(o.mid_src>=0 && o.fine_src>=0 && o.mid_src<=o.nsrc && o.fine_src<=o.nsrc &&
        o.consensus_step>=2 && o.consensus_step<=8 && o.early>=0 && o.early_level>0,"Invalid view budget");
    require(o.derive_planes>=0 && o.derive_planes<=24 && o.slope_cutoff>0 && o.slope_cutoff<=16 &&
        (!o.derive_planes || (o.plane_fusion && o.gs=="surface" && o.from_gs.empty())),
        "Use --derive-planes radius 1..24 with --plane-fusion and --gs surface");
    require(o.plane_fusion>=0 && o.plane_fusion<=4 && o.min_cos>0 && o.min_cos<=1 && o.incidence>=0 &&
        o.incidence<=1 && (!o.plane_fusion || (!o.dense && !o.retain && !o.ground && o.evidence.empty() &&
        !o.complete && !o.smooth)), "Plane fusion requires matched, unmodified depth planes");
    require(o.visibility>=0 && o.vis_support>=0 && o.vis_band>0 && (o.vis_samples==1||o.vis_samples==5) &&
        ((!o.visibility&&!o.vis_support)||o.fit>0),"Invalid visibility test configuration");
    require(o.patch_size>=1 && o.patch_size<=12 && o.patch_fit>=0 && o.patch_fit<=1.3f &&
        o.patch_clean>=0 && o.patch_spread>=-.8f && o.patch_band>0 && o.patch_color>=0,"Invalid neighborhood options");
    require(o.aperture>=0 && o.aperture<=1 && o.phase>=0 && o.phase<=2 && o.tone>=0 && o.tone<=1 &&
        o.score_start>=0 && o.score_start<1 && o.peaks>=0 && o.peaks<=2 && o.wide>=0 && o.narrow>=0,
        "Invalid patch correlation settings");
    require(o.triangulate>=0 && o.triangulate<=3 && (!o.triangulate || !o.dense) && o.roundtrip>=0 &&
        o.plane_gain>=0 && o.opposition>=0 && o.support_power>=0,"Invalid ray triangulation settings");
    require(o.queue>=1 && o.queue<=8 && (o.queue==1 || (o.stream && !o.nvjpeg)), "Use 1..8 in-flight uploads per decoder thread with --stream");
    require(!o.polish || (o.polish>=1 && o.polish<=6 && o.subpixel_batch>0 && o.polish_views>=0 &&
        o.polish_views<=o.nsrc && o.polish_radius>=.25f && o.polish_radius<=4 &&
        o.polish_range>0 && o.polish_tilt>=0 && o.polish_bias>=0 && o.polish_bias<=1.f &&
        o.polish_geometry>=0 && o.polish_trust>=0 && o.polish_trust<=1.f &&
        o.polish_prior>.001f && o.polish_delta>=.1f && o.polish_delta<=2.f),"Invalid subpixel alignment");
    require(o.subpixel_batch>=0 && o.subpixel_batch<=512 && o.subpixel_passes>=0 && o.subpixel_passes<=32 &&
        o.subpixel_src>=0 && o.subpixel_src<=o.nsrc && o.subpixel_tol>0 && o.subpixel_window>=0,
        "Invalid fine stereo settings");
    require(o.frusta>=0 && o.frusta<=2,"Frustum grouping must be 0, 1 or 2");
    require(!o.micro_peers || (o.peers && double(o.zmax)/o.zmin<2.e9), 
        "Micro peers require --peers and a Z range of fewer than 31 octaves");
    require(o.fine_lift>=0 && o.fine_lift<=6 && (o.fine_patch==13||o.fine_patch==9||o.fine_patch==5) &&
        (o.fine_lift || o.fine_patch==13) && (!o.fine_lift || (o.subpixel_batch &&
        !o.subpixel_passes && !o.aperture && !o.phase && !o.tone && o.score_start==.3f && o.peaks==1.f)),
        "Fine lift requires batched fine stereo without propagation or experimental correlation changes");
    require(!o.peers || o.subpixel_batch,"Full-scale neighbors require --subpixel-batch");
    require(!o.subpixel_batch || (!o.dense && !o.retain && !o.ground && (!o.plane_fusion||o.derive_planes) &&
        o.replay.empty() && o.evidence.empty() && !o.dump_depth && o.from_gs.empty()),
        "Batched fine stereo requires unmodified matched parent planes");
    require(o.transfer>=0 && o.transfer<=16 && o.transfer_min>=2 && o.transfer_min<=o.transfer_max &&
        o.transfer_max<=8 && o.transfer_gain>=0 && o.transfer_trust>=0 && o.transfer_stop>=0 &&
        o.transfer_tol>0 && o.transfer_free>=0 && o.transfer_window>=0 &&
        o.transfer_stride>=0 && o.transfer_stride<=256, "Invalid transfer settings");
    require(o.readahead>=0 && o.readahead<=32 && o.prepare_output>=0 && o.prepare_output<=32 &&
            (!o.prepare_output || o.mapped_output),"Use 0..32 read or mapped-output preparation workers");
    require(o.track_threads>=0 && o.track_threads<=128,"Invalid track workers");
    require(!o.paths || (o.planes>=64 && o.planes<=256 && !(o.planes%32) && o.paths>0 &&
        o.paths<=4 && o.path_slope>=0 && o.path_slope<=o.path_break && o.path_break<=8 &&
        o.path_edge>=0 && o.path_jitter>=0 && o.path_jitter<=1 && o.path_tilt>=0 &&
        o.path_tilt<=2 && o.path_bonus>=0 && o.path_bonus<=5 && o.path_width>.01f &&
        o.pose_only && o.replay.empty() && o.evidence.empty() && !o.auxiliary && !o.rectify),
        "Semi-global paths require between 64 and 256 planes in groups of 32");
    require(!(o.axis_reserve || o.axis_relax || o.axis_density) || (o.ray_spread>0 &&
        o.refine_views>0 && o.axis_reserve>=0 && o.axis_reserve<60000 &&
        o.axis_relax>=-1.f && o.axis_relax<=1.5f && o.axis_onset>=0 && o.axis_full>o.axis_onset &&
        o.axis_full<=1.f && o.axis_density>=-1 && o.axis_density<=1),
        "Invalid adaptive fine-view budget");
    require(!o.ray_spread || (o.ray_spread>.01f && o.ray_spread<=1.f && o.ray_min>.3f &&
        o.ray_min<=1.f && o.ray_max>=1.f && o.ray_max<4.f && o.ray_power>=0 && o.ray_power<3.f &&
        o.ray_far>=0 && o.ray_far<=2.f && o.ray_gain>=0 && o.ray_gain<3.f &&
        o.ray_tol>=0 && o.ray_tol<=1.f && o.ray_window>=0 && o.ray_window<=1.f && (o.pose_only||o.moments.enabled) &&
        !o.auto_scale && !o.focus_units && o.from_gs.empty() && !o.camera_budget && o.view_fraction==1.f),
        "Expected full calibration and normalized ray spread");
    require(!o.hermite || (o.hermite>.01f && o.hermite<1 && o.hermite_step>=2 && o.hermite_step<=24 &&
        o.hermite_radius>=1 && o.hermite_radius<=256 && o.hermite_pairs>=1 && o.hermite_pairs<=4 &&
        o.hermite_views>=3 && o.hermite_views<=512 && o.hermite_color>0 && o.hermite_curve>=0 &&
        o.hermite_curve<=2 && o.hermite_band>.1f && o.hermite_band<15 && o.hermite_veto>=0 &&
        o.hermite_votes>.01f && o.hermite_sigma>=.4f && o.hermite_sigma<=3 &&
        o.gs=="surface" && o.chart!=2 && o.from_gs.empty() && o.color && !o.bend),
        "Hermite interpolation requires posed photographs and a Gaussian field");
    require(!o.birth_ring || (o.birth_ring>=o.births && o.birth_ring<=32 && o.birth_mode==2 && o.births>1),
        "Neighbor support requires direct births and at least two observations");
    require(!o.scout || (o.scout>=4 && o.scout<=512 && o.scout_passes>=0 && o.scout_passes<20 &&
        o.pose_only && !o.paths && o.from_gs.empty() && o.replay.empty() && o.evidence.empty() &&
        o.consensus>0 && o.consensus_step<=16),"Invalid all-view initialization");
    require(!o.pair_measured || (o.pair_measured>0 && o.pair_measured<=1 && o.pair_mutual>=0 &&
        o.pair_mutual<=2 && o.pose_only && o.parallax>0 && o.scale<8 && o.replay.empty() &&
        o.evidence.empty() && o.from_gs.empty()),"Invalid measured pairs");
    require(!o.refine_views || (o.refine_views>o.ncheck && o.refine_views<65536 &&
        (o.refine_at==4||o.refine_at==8||(o.scout&&o.refine_at==16)) && o.refine_at>o.scale && o.refine_quality>=0 &&
        !o.camera_budget && o.view_fraction==1 && !o.compact && o.color && o.pose_only &&
        o.hint>0 && o.consensus>0 && o.refine_at>=o.consensus_step && !o.retain &&
        !o.rectify && !o.auxiliary && o.evidence.empty() && o.replay.empty() && !o.save_stereo &&
        !o.dump_depth && !o.focus_units && !o.auto_scale && o.from_gs.empty()),
        "Fine reference budgeting needs a coarser full-view consensus pass");
    require(o.camera_budget>=0 && o.view_fraction>0 && o.view_fraction<=1 && o.selection>=1 &&
        o.selection<=4 && o.view_direction>=0 && (!o.camera_budget || o.view_fraction==1),
        "Choose a positive camera budget or a fraction in (0,1]");
    require(o.bridge>=0 && o.bridge<=3 && o.bridge_step>=2 && o.bridge_step<=64 && o.bridge_span>0 &&
        o.bridge_span<=2048 && o.bridge_rays>0 && o.bridge_rays<=8 && o.bridge_color>0 &&
        o.bridge_min>=0 && o.bridge_band>0 && o.bridge_weight>0 && o.bridge_views>0 &&
        (!o.bridge || (o.evidence.empty() && o.replay.empty() && (!o.plane_fusion||o.derive_planes) && !o.ground &&
        o.color && o.from_gs.empty())),"Invalid bracketed plane completion settings");
    require(o.relay>=0 && o.relay<=3 && o.relay_tile>=8 && o.relay_tile<=256 && o.relay_span>=0 &&
        o.relay_span<=6 && o.relay_step>=1 && o.relay_step<=o.relay_tile && o.relay_mass>=0 && o.relay_views>0 &&
        o.relay_min>0 && o.relay_min<=1 && o.relay_color>0 && o.relay_weight>0 && o.relay_band>0 &&
        (!o.relay || (o.evidence.empty() && o.replay.empty() && (!o.plane_fusion||o.derive_planes) && !o.ground &&
        o.color && o.from_gs.empty())),"Invalid plane relay settings");
    require(o.extend>=0 && o.extend<=4 && o.extend_min>0 && o.extend_cos>=0 && o.extend_cos<=1 &&
        o.extend_error>0 && o.extend_edge>0 && o.extend_alpha>=0 &&
        std::isfinite(o.extend_min+o.extend_error+o.extend_edge+o.extend_alpha) &&
        (!o.extend || o.gs=="surface"),"Invalid coarse field configuration");
    require(o.lift>=0 && o.lift<=6 && (o.lift_patch==13||o.lift_patch==9||o.lift_patch==5) &&
            (o.lift || o.lift_patch==13) && (!o.lift || (o.scale!=8 &&
            !(o.scale==2 ? o.fine : o.mid) && !o.aperture && !o.phase && !o.tone &&
            o.score_start==.3f && o.peaks==1.f && o.evidence.empty() && o.replay.empty() && o.from_gs.empty())),
            "Fused lift requires a final level without propagation or experimental correlation changes");
    require(o.flyover>=0 && o.flyover<=4 && o.fly_step>=1 && o.fly_step<=8 && o.fly_fit>=0 && o.fly_fit<=8 &&
        o.fly_disparity>0 && o.fly_disparity<.6f && o.fly_ratio>=.5f && o.fly_ratio<=6.f &&
        o.fly_gain>0 && o.fly_mass>=0 && o.fly_views>=0 && o.fly_color>0 && o.fly_search>=0 &&
        o.fly_replace>=0 && o.fly_radius>=.5f && o.fly_radius<=4.f && o.fly_relax>=0 &&
        (!o.flyover || (o.gs=="surface" && o.color && (!o.plane_fusion||o.derive_planes) && o.evidence.empty())),
        "Flyover needs colored Gaussian surfaces without cached evidence or plane fusion");
    require(o.jpeg_parts>=1 && o.jpeg_parts<=32 && !(o.jpeg_parts&(o.jpeg_parts-1)) &&
            (o.jpeg_parts==1||o.duo_jpeg),"Use 1, 2, 4, 8, 16 or 32 JPEG intervals with --duo-jpeg");
    require(o.jpeg_trial>=0 && o.jpeg_trial<=o.jpeg_chunk,"JPEG trial suffix must fit one chunk");
    require(o.backfill>=0 && o.backfill_limit>0 && o.backfill_gain>0 && o.backfill_confidence>=0 &&
        o.backfill_visibility>=0 && o.backfill_mass>=0 && o.backfill_sigma>0 && o.backfill_min>=0 &&
        o.backfill_arc>=0 && o.backfill_arc<=8 &&
        (!o.backfill || (o.backfill>=1 && o.backfill<=8 && o.gs=="surface" && !o.plane_fusion &&
         o.backfill*o.backfill_sigma*o.pitch<=4.f*o.voxel)),
        "Backfill requires Gaussian surfaces with a second radius of at most four mesh voxels");
    require(o.length_unit>1.e-8f && o.length_unit<1.e8f,"Invalid working length unit");
    require(o.pitch_factor>0 && (o.auto_scale || o.pitch_factor==1) &&
        (!o.auto_scale || (o.from_gs.empty() && o.replay.empty() && o.evidence.empty() &&
                           (!o.pose_only || o.hint>0))),
        "Automatic scale requires posed input with tracks or --pose-only --hint Z");
    require(!o.retune || (!o.from_gs.empty() && o.gs=="surface"),"--retune needs --from-gs");
    require(o.front>=0 && o.front_soft>=0 && o.front_soft<=1.f && o.front_band>0 &&
        (!o.front || (o.from_gs.empty() && o.gs=="surface" &&
        ((o.front_mode==1 && o.fit>0 && o.trim>0) || (o.front_mode==2 && o.chart==1)))),
        "Camera visibility requires posed surface input and trim or chart mode 1");
    require(!o.sensor_weight || (o.sensor_weight>=-2 && o.sensor_weight<=2 &&
        (o.sensor_dim==2 || o.sensor_dim==4 || o.sensor_dim==6 || o.sensor_dim==8) &&
        (o.sensor_step==8 || o.sensor_step==4) && o.sensor_step>o.scale &&
        o.sensor_rounds>=1 && o.sensor_rounds<=24 && o.rectify_ncc>.25f && o.rectify_ncc<1.f &&
        o.rectify_contrast>0 && o.rectify_contrast<50.f && o.rectify_band>.01f && o.rectify_band<10.f &&
        o.rectify_prior>.01f && o.rectify_prior<5000 && o.rectify_limit>.01f && o.rectify_limit<=5.f &&
        o.rectify_samples>=64 && o.rectify_samples<=65536 && o.rectify_sources>=1 && o.rectify_sources<=128 &&
        o.color && o.pose_only && !o.compact && !o.rectify && !o.auxiliary && o.replay.empty() &&
        o.evidence.empty() && o.from_gs.empty() && (!o.refine_views || o.refine_at>=o.sensor_step)),
        "Invalid epipolar image adjustment");
    require(!o.rectify || (o.rectify>=-1.f && o.rectify<=2.f && o.pose_only && o.from_gs.empty() &&
            o.color && !o.compact && o.evidence.empty() && o.replay.empty() && !o.dump_depth &&
            o.rectify_ncc>.25f && o.rectify_ncc<1.f && o.rectify_contrast>0 && o.rectify_contrast<50.f &&
            o.rectify_band>.01f && o.rectify_band<10.f && o.rectify_prior>.01f && o.rectify_prior<=1000.f &&
            o.rectify_limit>.01f && o.rectify_limit<=10.f && o.rectify_samples>=64 && o.rectify_samples<=65536 &&
            (o.rectify_step==2 || o.rectify_step==4) && o.rectify_sources>=1 && o.rectify_sources<=128),
            "Invalid RGB calibration options");
    require((!o.photo_mp && o.photo_scale==1.f) ||
           (o.raw_full && o.photo_mp>=0 && o.photo_mp<1920 &&
            o.photo_scale>=.125f && o.photo_scale<=1.f &&
            o.from_gs.empty() && (o.pose_only||o.moments.enabled) && !o.hold),"Invalid photo budget");
    require(std::abs(o.shift_x)<=8.f && std::abs(o.shift_y)<=8.f &&
            ((!o.shift_x && !o.shift_y) || (o.pose_only && o.from_gs.empty())),
            "Sensor offsets require a pose-only experiment");
    require((o.sample_pixels==-1.f || (o.sample_pixels>=0 && o.sample_pixels<10.f &&
             o.gs=="surface" && o.pose_only && o.from_gs.empty())) &&
            o.sample_depth>.05f && o.sample_depth<.95f && o.sample_views>.05f && o.sample_views<.95f &&
            o.sample_min>.3f && o.sample_min<=o.sample_max && o.sample_max<=10.f &&
            o.sample_falloff>=0.f && o.sample_falloff<4.f,"Invalid sample scale");
    require(!o.elliptic || (o.gs=="surface" && !o.from_gs.empty() && !o.retune &&
        !o.consolidate && !o.span && !o.chart),"Anisotropic reload uses the direct surface path");
    require(!o.ellipse_cell || (o.gs=="surface" && o.from_gs.empty() && o.chart!=2 &&
        o.ellipse_cell>=1.01f && o.ellipse_cell<=8 && o.ellipse_noise>0 && o.ellipse_noise<3 &&
        o.ellipse_cos>=.15f && o.ellipse_cos<=1.f && o.ellipse_cmax>0 && o.ellipse_cmax<=500 &&
        o.ellipse_mass>=0 && o.ellipse_mass<3 && o.ellipse_scale>=.44f && o.ellipse_scale<=2.f &&
        o.ellipse_ratio>=1 && o.ellipse_ratio<12 && o.ellipse_gain>.01f && o.ellipse_gain<=4.f &&
        (!o.export_gs || o.async_gs)), "Invalid Gaussian covariance fit");
    require(!o.net || ((o.gs=="surface"||o.moments.enabled) && o.net>=3 && o.net<=8 && o.net_stage>=0 && o.net_stage<=2 &&
        o.net_fit>=0 && o.net_fit<=1.6f && o.net_prior>=.001f && o.net_prior<=3.f &&
        o.net_center>=-.25f && o.net_center<=1.f && o.net_clean>=0 && o.net_clean<=1),
        "Invalid dual surface net");
    require(!o.arc() || (o.gs=="surface" && o.arc_pass>=0 && o.arc_pass<=2 &&
        o.arc_blend>=-2 && o.arc_blend<=3 && o.arc_width>=.45f && o.arc_width<=2 &&
        o.arc_band>=0 && o.arc_band<=6 && o.arc_depth>=.45f && o.arc_depth<=2 &&
        o.arc_center>=0 && o.arc_center<=10), "Invalid integrated normal field settings");
    require(o.basis_views>=0 && o.basis_views<=255 && o.basis_angle>=0 && o.basis_angle<=1 &&
        o.basis_min>=0 && o.basis_min<=1 && o.basis_motion>=0 && o.basis_motion<=1 &&
        o.footprint_start>=.05f && o.footprint_start<=5.f && o.footprint_gain>=0 && o.footprint_gain<=1 &&
        o.footprint_alpha>=0 && o.footprint_alpha<=4 && o.footprint_cut>=0 && o.footprint_cut<=3 &&
        (!(o.basis_views || o.basis_angle || o.basis_motion || o.footprint_gain || o.footprint_alpha || o.footprint_cut)
          || (o.gs=="surface" && o.fit>0 && o.visibility>0 && o.from_gs.empty())),
        "Invalid confidence calibration");
    require(!o.sheet_tile || (o.sheet_tile>=5 && o.sheet_tile<=64 && o.sheet_seeds>=3 && o.sheet_seeds<=32 &&
       o.sheet_views>=1 && o.sheet_views<=64 && o.sheet_gap>=0 && o.sheet_gap<=12 &&
       o.sheet_tol>.00001f && o.sheet_tol<.05f && o.sheet_weight>0 && o.sheet_weight<6 &&
       o.sheet_slope>0 && o.sheet_slope<25 && o.sheet_smooth>=0 && o.sheet_smooth<=.75f &&
       o.sheet_need>=0 && o.sheet_rgb>=0 && o.sheet_veto>=0 && o.sheet_hits>0 && o.color &&
       o.pose_only && o.evidence.empty() && o.from_gs.empty()),
       "Invalid planar tile parameters");
    require(!o.peak_fit || (o.chart==1 && o.gs=="surface" && o.color && o.from_gs.empty() &&
        o.peak_fit>0 && o.peak_fit<=3 && o.peak_step>0 && o.peak_step<=3 && o.peak_radius>0 &&
        o.peak_radius<16 && o.peak_noise>=.01f && o.peak_dc>=0 && o.peak_prior>=0 &&
        o.peak_angular>0 && o.peak_angular<1 && o.peak_robust>=0 && o.peak_min>.01f &&
        o.peak_band>=0 && (o.peak_levels==1||o.peak_levels==2) && o.peak_smooth>=0 && o.peak_smooth<=20),
        "Invalid peak fit");
    require(o.bend_flat>=0 && o.bend_flat<=1 && o.bend_noise>0 && o.bend_noise<256 &&
            o.bend_visible>=0 && o.bend_arc>=0 && o.bend_arc<=1 && o.bend_clip>=0 &&
            o.bend_clip<=1 && o.bend_window>0 && o.bend_window<100, "Invalid patch evidence");
    require(!o.bend || (o.bend>=3.f && o.bend<=24.f && o.gs=="surface" && o.color &&
            o.from_gs.empty() && o.chart!=2 && o.bend_slope>=.09f && o.bend_slope<1.5f &&
            o.bend_mass>=.001f && o.bend_mass<1.5f && o.bend_alpha>=.05f && o.bend_alpha<1.f &&
            o.bend_veto>=0.f && o.bend_veto<=100.f && o.bend_tension>=0.f && o.bend_tension<=25.f &&
            o.bend_stiff>=1.f && o.bend_stiff<10000.f && o.bend_rgb>=0.f && o.bend_rgb<256.f &&
            o.bend_lines>=1 && o.bend_lines<=4 && o.bend_radius>=1 && o.bend_radius<=64 &&
            o.bend_levels>=1 && o.bend_levels<=5 && o.bend_iter>=1 && o.bend_iter<=180),
            "Invalid thin plate options");
    require(!o.observe || (o.observe>0.f && o.observe<1000.f && o.gs=="surface" &&
            o.from_gs.empty() && o.color && o.chart==1 && (!o.front || o.front_mode==2) &&
            o.obs_back>=0 && o.obs_free>=0 && o.obs_hit>=0 && o.obs_rgb>=0 &&
            o.obs_contrast>=0 && o.obs_noise>0.f && o.obs_noise<100.f &&
            std::isfinite(o.obs_back+o.obs_free+o.obs_hit+o.obs_rgb+o.obs_contrast)),
            "Chart observation requires RGB, posed images and chart mode 1");
    require(!o.curve || (o.gs=="surface" && o.curve>=3.f && o.curve<=80.f &&
            o.curve_mass>0.f && o.curve_mass<=1.f && o.curve_cos>=.2f && o.curve_cos<1.f &&
            o.curve_error>0.f && o.curve_error<12.f && o.curve_alpha>0.f && o.curve_alpha<1.f &&
            o.curve_balance>0.f && o.curve_balance<2.f && o.curvature>=0.f && o.curvature<=2.f &&
            o.curve_veto>=0.f && o.curve_veto<=100.f && o.curve_side>=3 && o.curve_side<=8 &&
            (o.from_gs.empty() || (o.retune && !o.curve_veto))),
            "Invalid sphere completion. Disk-only retuning requires --curve-veto 0.");
    require(!o.pool || (o.pool>0.f && o.pool<=1.f && o.pool_band>.05f && o.pool_band<=3.f &&
        o.pool_cancel>=0.f && o.pool_cancel<=10.f && o.pool_widen>=0.f && o.pool_widen<=1.f &&
        o.births>0 && o.from_gs.empty() && o.gs=="surface" &&
        o.pitch*o.sigma*o.birth_scale*(1.f+o.pool_widen)<=3.99f*o.voxel),
        "Cell averaging needs a Gaussian birth with valid radius");
    require(!o.crossing || (o.crossing>0.f && o.crossing<=2 && o.cross_target>.05f && o.cross_target<=8.f &&
        o.cross_band>.2f && o.cross_band<=12.f && o.cross_blend>=0.f && o.cross_blend<=1.f &&
        o.cross_prior>.001f && o.cross_prior<=4 && o.cross_free>=0 && o.cross_free<=16 &&
        o.cross_views>=1 && o.cross_views<=1024 && (o.cross_taps==1 || o.cross_taps==5) &&
        o.cross_trim>=0 && o.cross_trim<1.f && o.from_gs.empty() && o.gs=="surface" && !o.chart),
        "Opacity calibration requires rendered disks and source stereo");
    require(o.shadow>=0 && o.shadow<=1.20f && o.detail>=0 && o.detail<=42 && o.detail_noise>.01f &&
            o.detail_range>=1 && o.detail_range<=1024 && o.detail_blur>=0 && o.detail_blur<=.80f &&
            o.detail_min>=1 && o.detail_max>=o.detail_min && o.detail_max<=8,"Invalid stereo contrast settings");
    require(!o.auxiliary || ((o.auxiliary==1 || o.auxiliary==2) && o.gap && o.pose_only &&
        o.color && !o.compact && o.replay.empty() && o.evidence.empty() && o.nsrc>=5 &&
        o.aux_votes>=1 && o.aux_votes<=5 && o.aux_planes>=8 && o.aux_planes<=256 &&
        o.aux_adapt>=0 && o.aux_adapt<=3 && o.aux_tile>=32 && o.aux_tile<=256 &&
        o.aux_angle>.02f && o.aux_angle<1.f && o.aux_tol>.0001f && o.aux_tol<.05f &&
        o.aux_front>=0 && o.aux_window>.1f && o.aux_window<=3.f && o.aux_free>=0 &&
        o.aux_hits>=0 && o.aux_tone>=0 && o.aux_tone<=1),
        "Complementary sweep requires the original RGB photographs and a gap scale");
    require(!o.gap || (o.gap>=1.2f && o.gap<=3.2f && o.gap_gain>.01f && o.gap_gain<=2.f &&
        o.gap_keep>.001f && o.gap_keep<1.f && o.gap_limit>.01f && o.gap_limit<20 &&
        o.gap_align>=0.f && o.gap_align<=1.f && o.gap_span>=.5f && o.gap_span<=2.f &&
        o.gap_seed>=1 && o.gap_seed<=8 && o.gap_birth>=0 && o.gap_birth<=16 &&
        o.gs=="surface" && o.from_gs.empty() && !o.backfill && !o.ground_splat),
        "Gap coverage needs a posed Gaussian field with a second scale between 1.2 and 3.2");
    require(!o.chart || (o.chart>=1 && o.chart<=2 && o.gs=="surface" && o.export_gs &&
        o.chart_width>=.2f && o.chart_width<=2.f && o.chart_tau>=.1f && o.chart_tau<=8.f &&
        o.chart_min>=.001f && o.chart_min<1.f && o.chart_sharp>=0.f && o.chart_sharp<1.f &&
        o.chart_offset>=0.f && o.chart_offset<=1.5f && o.chart_floor>=0.f && o.chart_floor<=1.f &&
        o.chart_filter>=0.f && o.chart_filter<=2.f && o.chart_level>0.f && o.chart_level<=2.f),
        "Invalid surface chart or missing --export-gs");
    require(o.guide_area>=0.f&&o.guide_area<.995f,"Invalid projected triangle area limit");
    require(o.guide>=0&&o.guide<=256&&o.guide_warm>=0&&o.guide_solve>=1&&o.guide_solve<=256&&
            o.guide_rounds>=1&&o.guide_rounds<=8&&o.guide_angle>.01f&&o.guide_prior>=0&&o.guide_prior<=10&&
            o.guide_pin>=0&&o.guide_pin<=.5f&&o.guide_arc>=0&&o.guide_arc<=1.3f&&o.guide_range>0&&
            o.guide_tangent>=0&&o.guide_tangent<=.48f&&o.guide_rate>0&&o.guide_rate<=.82f,
            "Invalid guided chord settings");
    require(o.tangent_passes>=0 && o.tangent_passes<=20 && o.tangent_sigma>0.f &&
            o.tangent_sigma<=8.f && o.tangent_blend>0.f && o.tangent_blend<=1.f,
            "Tangent filtering requires 0..20 passes, sigma in (0,8] and a blend in (0,1]");
    require(o.fan_keep==-1.f || (o.cluster>0 && o.fan_keep>=0.f && o.fan_keep<1.f),"--fan-keep requires --cluster and a ratio in [0,1)");
    require((o.cluster==0 || (o.cluster>=1 && o.cluster<=8)) && o.quadric>=0 &&
            o.quadric<=100 && (!o.cluster || (o.relax>=-4 && o.relax<=4)),
            "Cluster size must be 0 or 1..8, with nonnegative quadric damping and at most four smoothing steps");
    require((o.span==0 || (o.span>=2 && o.span<=20 && o.gs=="surface" &&
          (o.from_gs.empty() || o.span_veto==0.f))) &&
          o.span_pitch>=3.f && o.span_pitch<=12.f && o.span_size>=.15f &&
          o.span_size*o.span_pitch<=4.f && o.span_error>0 && o.span_error<=2.f &&
          o.span_mass>0 && o.span_cos>=.25f && o.span_cos<=1.f &&
          o.span_alpha>0 && o.span_alpha<1.f && o.span_veto>=0.f &&
          o.span_lines>=1 && o.span_lines<=4 && std::isfinite(o.span_veto+o.span_mass),
          "Invalid span. For disk-only extraction, disable the camera veto explicitly.");
    require((o.consolidate==0.f || (o.consolidate>=1.f && o.consolidate<=4.f && o.gs=="surface" &&
          o.pitch*o.sigma>=.05f*o.voxel && o.pitch*o.sigma<=4.f*o.voxel)) &&
          o.merge_min>0.f && o.merge_alpha>0.f && o.merge_alpha<=8.f &&
          o.merge_sigma>=.15f && o.merge_sigma*o.consolidate<=4.f &&
          o.merge_soft>=0.f && o.merge_coherence>=0.f &&
          std::isfinite(o.merge_soft+o.merge_sigma+o.merge_min+o.merge_coherence),
          "Invalid Gaussian consolidation parameters");
    require(o.optical>=0 && o.optical<=20 && o.isolate>=0 && o.trim>=0 && o.trim<1 &&
        o.recolor>=0 && o.recolor<=1 && o.highpass>=0 && o.highpass<=3 &&
        o.density_power>=.1f && o.density_power<=8.f && o.alpha_gain>0 && o.alpha_gain<=40.f &&
        (!o.recolor || (o.color && o.fit && o.evidence.empty())) &&
        (!o.highpass || o.recolor>0),"Invalid optical calibration or color refinement");
    const auto &ip=o.info;
    require(ip.mode>=0&&ip.mode<=3&&ip.range>=.1f&&ip.floor>=0&&ip.floor<=1&&
            ip.flat>=0&&ip.flat<=4&&ip.power>=0&&ip.power<=1&&(!(ip.mode&1)||o.fine_lift)&&
            (!(ip.mode&2)||o.lift),"Invalid directional matching configuration");
    const auto& pool=o.shortlist;
    require(!pool.picks||(pool.picks>=1&&pool.picks<=4+pool.exchange&&pool.exchange>=0&&pool.exchange<=4&&
            pool.disparity>.001f&&pool.trim>=0&&pool.tilt>=0&&pool.band>0&&pool.home>0&&pool.foreign>0&&
            pool.chroma>=0&&o.fine_lift&&o.subpixel_batch&&!ip.bracket&&!(ip.mode&1)),"Invalid final plane selection");
    require(ip.bracket>=0.f&&ip.bracket<=3.f&&(!ip.bracket||(!(ip.mode&1)&&o.fine_lift>=1&&o.fine_lift<=4))&&
            ip.anchor>=0&&ip.adjust>=0&&ip.adjust<=4&&ip.certainty>=0&&ip.certainty<=1&&ip.robust>=0&&ip.weight>=0,
            "Parallax fitting requires a standard 1-4 parent fine lift");
    const auto &m=o.moments;
    if(m.enabled){
        require(o.gs=="off"&&!o.export_gs&&o.from_gs.empty()&&o.evidence.empty()&&o.color,"Moment fusion requires direct stereo with RGB");
        require(m.views>=1&&m.views<=32&&m.radius>=1&&m.radius<=6&&m.passes>=1&&m.passes<=6 &&
            m.reach>=1.0f&&m.reach<=5.5f&&m.spread>.2f&&m.band>.05f&&m.weight>=0&&m.weight<=2&&m.smooth>=0&&m.smooth<=1.5f&&
            m.strength>0.f&&m.coherence>=0.f&&m.coherence<=1.f&&m.rejection>=0&&m.minimum>=0&&m.balance>0&&m.levels>=0&&m.levels<=5,
            "Invalid moment fusion parameters");
        require((!m.apron||(m.apron>=m.reach&&m.apron<=6.5f))&&m.margin>=0&&m.limit>.01f&&
                m.bridge>=0&&m.bridge<=2&&m.soften>=0&&m.soften<=1&&m.shrink>=0&&m.shrink<=1&&m.retain>=0,
                "Invalid secondary footprint");
        require(!m.rim||(o.foreground&&m.rim>0&&m.rim<=20&&m.bright>=0&&m.bright<=1&&
            m.sight>0&&m.gate>.1f&&m.veto>=0&&m.stitch>=0&&m.stitch<=1&&m.outlier>0),
            "Invalid foreground completion options");
        require(!m.packed||(o.subpixel_batch&&!o.complete&&!o.smooth&&!o.split_maps&&!o.derive_planes&&
            !o.sheet_tile&&!o.flyover&&o.sample_pixels<0),"Unsupported packed stereo consumer");
        require(m.chart_radius>=0&&m.chart_radius<12&&(!m.chart_radius||(m.paint&&m.chart_noise>.01f&&
            m.chart_min>=0&&m.chart_min<.99f&&m.chart_repeat>=0&&m.chart_repeat<=1&&m.chart_veto>=0&&
            m.chart_confirm>=0&&m.chart_confirm<=1&&m.chart_exponent>=.1f&&m.chart_exponent<=8)),
            "Invalid shared chart support");
        require(!m.paint||(m.paint>0&&m.paint<=64&&m.panels>0&&m.paint_rgb>0&&m.paint_gradient>0&&
                m.paint_angle>.001f&&m.paint_affinity>0&&m.paint_decay>0&&m.paint_decay<=1&&
                m.paint_care>=0&&m.paint_care<=1&&m.paint_expand>=0&&m.paint_expand<=2),
                "Invalid chart photometry settings");
        require(m.panel_outward==0||(m.panels&&m.panel_outward>0&&m.panel_outward<=1),
                "Outward visibility threshold requires panels and a fraction in [0,1]");
        require(!m.panels||(m.panels>0&&m.panels<=24&&m.panel_mode>0&&m.panel_mode<8&&
            m.panel_gap>=1&&m.panel_gap<=40&&m.panel_budget>=5000&&m.panel_budget<=1200000&&
            m.panel_min>.00001f&&m.panel_sigma>.1f&&m.panel_sigma<=8&&m.panel_extent>0&&
            m.panel_cell>=2&&m.panel_cell<=16&&m.panel_mass>.01f&&m.panel_sight>=0&&m.panel_guard>=0&&
            m.panel_core>=.005f&&m.panel_core<=1&&m.panel_blend>=0&&m.panel_blend<=1&&m.panel_limit>.001f&&
            m.panel_depth>0&&m.panel_relax>=0&&m.panel_relax<=1&&m.levels>0&&!m.rim&&!m.extrapolate),
            "Invalid measured plane settings");
        require(!m.reach_steps||(m.panels&&!m.paint&&!m.panel_outward&&m.panel_sight>0.f&&
            m.reach_steps>0&&m.reach_steps<=512&&m.reach_trials>=64&&m.reach_trials<=65536&&
            m.reach_decay>0.f&&m.reach_decay<=1.f&&m.reach_occlude>=0.f&&m.reach_occlude<=1.f&&
            m.reach_power>=0.f&&m.reach_power<=12.f),"Invalid tangent chart propagation");
        require(!m.structure||(m.pyramid&&m.structure>0&&m.structure<=3&&m.form_steps>0&&m.form_steps<=4&&
            m.form_arm>=0&&m.form_arm<=10&&m.form_span>.001f&&m.form_sigma>.01f&&m.form_limit>.01f&&
            m.form_noise>=0&&m.form_radius>=0&&m.form_radius<=20&&m.form_protect>=0&&m.form_protect<=1&&
            m.form_gain>=0&&m.form_gain<=1&&m.form_height>=0&&m.form_height<=1.5f&&
            m.form_precision>=0&&m.form_precision<=100&&m.form_evidence>=0&&m.form_evidence<=5.f),"Invalid structure fit");
        require(m.pyramid>=0&&m.pyramid<=2&&m.recover>=0&&m.radius2>=1&&m.radius2<=12&&
            m.span2>.1f&&m.band2>.1f&&m.mass2>.01f&&m.crossfade>=0&&m.crossfade<=1&&
            m.reliable>=0&&m.reliable<1&&m.cut2>.001f&&m.carve>=0,"Invalid coarse field settings");
        require(m.affine>=0&&m.affine<=100&&m.affine_soft>=0&&m.affine_soft<=1&&m.affine_pin>0&&m.affine_loss>=0&&
                m.affine_sor>.1f&&m.affine_sor<=1.75f&&m.affine_align>.1f&&m.affine_align<=1&&m.affine_min>0&&
                m.affine_span>0&&m.affine_band>0&&m.affine_mix>=0&&m.affine_mix<=1,"Invalid affine interpolation settings");
        require(m.axial>=0&&m.axial<=1&&m.axial_loss>=0&&m.axial_loss<=.98f&&
                m.axial_weight>=0&&m.axial_weight<=1&&m.axial_anchor>=0&&m.axial_anchor<=64,
                "Invalid viewing-ray uncertainty model");
        require(!m.order||(m.levels>0&&!m.apron&&!m.transport&&m.order>=1&&m.order<=12&&
             m.order_axis>=0&&m.order_axis<=.95f&&m.order_floor>=0&&m.order_floor<=1&&
             m.order_cos>=-1&&m.order_cos<=.99f&&m.order_pin>=.0001f&&m.order_pin<=100&&
             m.order_limit>=.01f&&m.order_limit<=1.2f),"Invalid signed-distance ordering");
        require(!m.contour_parent||(m.contour>0&&m.pyramid&&(m.structure&1)&&
            m.contour_parent>0&&m.contour_parent<=8&&m.contour_tie>=0&&m.contour_tie<=1),
            "Invalid coarse-scale contour confidence");
        require(!m.contour||(m.contour>0&&m.contour<=24&&m.cross_mass>0&&
            m.contour_start>=0&&m.contour_start<=2&&m.contour_mixed>=0&&m.contour_mixed<=1&&
            m.contour_penalty>=0&&m.contour_penalty<=16),"Invalid contour regularization");
        require(m.cross_mass>=0&&m.cross_mass<=7.f&&m.cross_floor>0&&m.cross_floor<=1&&
            m.cross_alignment>=.1f&&m.cross_alignment<=1&&m.cross_average>=0&&m.cross_average<=7&&
            (!m.cross_mass||(m.levels&&m.coherence>.01f&&!m.apron&&!m.transport&&!m.flux&&!m.rim&&
            !m.panels&&!m.extrapolate&&!m.reproduce&&(!m.pyramid||m.structure==2||m.contour_parent>0)&&
            !o.net&&!o.support&&!o.corners)),"Invalid zero-crossing confidence or incompatible continuation");
        require(!m.jet||((m.visible>0||m.guard>0)&&!m.probe&&!m.light_steps&&
            m.jet>0&&m.jet<=5&&m.jet_jump>0&&m.jet_jump<=6&&m.jet_span>.1f&&m.jet_span<=8&&
            m.jet_band>.01f&&m.jet_exog>=0&&m.jet_exog<=1&&m.jet_flat>.00001f&&m.jet_ridge>=0&&
            m.jet_views>0&&m.jet_tilt>=0&&m.jet_tilt<=3&&m.jet_limit>.01f&&m.jet_limit<2&&
            m.jet_step>=0&&m.jet_step<=1.5f&&m.jet_side>=0&&m.jet_side<=6),"Invalid ray fit settings");
        require(!m.parallax_pairs||(m.visible>0&&m.guard>0&&m.facing>0&&m.votes>0&&m.diversity>0&&
            m.pair_noise>.02f&&m.pair_noise<100.f&&m.pair_scale>.001f&&m.pair_scale<100.f&&
            m.pair_shift>=0&&m.pair_shift<=2.f&&m.pair_release>=0&&m.pair_release<=100.f&&
            !m.probe&&!m.jet&&!m.returns&&!m.witness&&!m.light_steps),"Invalid parallax pair evidence");
        require(!m.returns||((m.visible>0||m.guard>0)&&!m.probe&&m.return_views>0&&m.return_mass>0&&
            m.return_face>0&&m.return_face<=1&&m.return_span>0&&m.return_span<=1&&m.return_air>=0&&
            m.return_radius>.05f&&m.return_radius<=20.f&&m.return_gain>=0&&m.return_gain<100.f&&
            m.return_shift>=0&&m.return_shift<=1.f&&m.return_release>=0&&m.return_release<=1&&
            m.return_cut>=0&&m.return_cut<=1.f),"Invalid centered depth vote");
        require(!m.vicinity||((m.visible>0||m.guard>0)&&m.vicinity_radius>0&&m.vicinity_radius<=3.5f&&
              m.vicinity_band>0&&m.vicinity_angle>0&&m.vicinity_angle<=1.5f&&m.vicinity_views>1&&m.vicinity_views<=32&&
              m.vicinity_gain>=0&&m.vicinity_gain<=50&&m.vicinity_focus>0&&m.vicinity_focus<=1&&m.vicinity_weight>0&&
              m.vicinity_air>=0&&m.vicinity_move>=0&&m.vicinity_move<=1&&m.vicinity_cut>=0&&m.vicinity_cut<=1),
              "Invalid neighborhood vote");
        require(!m.witness||((m.visible>0||m.guard>0)&&m.witness_views>1&&m.witness_views<=32&&
                m.witness_angle>.005f&&m.witness_angle<=1.4f&&m.witness_weight>0&&m.witness_face>0&&
                m.witness_gain>=0&&m.witness_gain<=100&&m.witness_air>=0&&m.witness_tilt>=0&&m.witness_tilt<=1&&
                m.witness_anchor>=0&&m.witness_anchor<=1&&m.witness_regular>=0&&m.witness_regular<=1&&
                m.witness_scale>0),"Invalid independent camera vote");
        require(!m.probe||((m.visible>0||m.guard>0)&&m.probe_world>0&&m.probe_world<=10.f&&
                m.probe_image>0&&m.probe_image<=5.f&&m.probe_peak>=0.f&&m.probe_peak<=1.f&&
                m.probe_occlusion>=0.f&&m.probe_occlusion<=100.f),"Invalid ray footprint settings");
        require(!m.atlas||(m.levels&&m.structure&&!m.apron&&!m.modal&&m.atlas_width>.25f&&
              m.atlas_width<=m.atlas_range&&m.atlas_range<=5.25f&&m.atlas_band>.01f&&m.atlas_conf>0&&
              m.atlas_gain>0&&m.atlas_gain<=1.5f&&m.atlas_support>0&&m.atlas_compress>=0&&
              m.atlas_align>=0&&m.atlas_align<=1&&m.atlas_clip>0&&m.atlas_clip<=2),
              "Invalid local elevation reconstruction");
        require(!m.radial_fit||(m.atlas&&m.radial_raw>=0&&m.radial_raw<=1&&m.radial_mass>=0&&m.radial_mass<=1&&
                m.radial_gain>=0&&m.radial_gain<=2&&m.radial_ridge>=.001f&&m.radial_clip>=0&&m.radial_clip<=1.5f&&
                m.radial_contrast>=.25f&&m.radial_contrast<=2&&m.plane_range>0&&m.plane_range<=1.5f),
                "Invalid radial fit");
        require(!m.contact||(m.levels&&m.contact>=1&&m.contact<=12&&m.contact_fit>=0&&m.contact_fit<=2&&
                m.contact_slope>=0&&m.contact_slope<=2&&m.contact_min>=0&&m.contact_min<=1&&
                m.contact_plane>=0&&m.contact_plane<=1&&m.contact_rate>=0&&m.contact_rate<=1.5f&&
                m.contact_hold>=0&&m.contact_anchor>=0&&m.contact_anchor<=2&&m.contact_conf>0&&m.contact_band>0&&
                m.contact_center>=0&&m.contact_center<=1&&m.contact_clip>=.001f&&m.contact_clip<=1),
                "Invalid trilinear contact or derivative constraints");
        require(!m.modal||(m.levels&&!m.apron&&m.reach<=3.5f&&m.modal_space>=0&&m.modal_depth>=0&&
                m.modal_mass>=0&&m.modal_order>=0&&m.modal_order<=1&&m.modal_turn>.0001f&&
                m.modal_gain>=-2&&m.modal_gain<=3&&m.modal_flat>=0&&m.modal_flat<=1&&m.modal_clip>0&&
                m.modal_clip<=1),"Invalid local distance mode");
        require(m.primitive>=0&&m.primitive<=2.f&&m.primitive_core>=0&&m.primitive_core<=.95f,
                "Invalid normal primitive weight");
        require(m.normal_chord>=0&&m.normal_chord<=1.f&&m.chord_decay>=0.f&&m.chord_decay<=1.f&&
                m.chord_flat>=0.f&&m.chord_flat<=1.f&&(!m.normal_chord||!m.primitive),"Invalid compact chord response");
        require(m.chord_shape>=-1.f&&m.chord_shape<=1.f&&(!m.chord_shape||m.normal_chord),
                "Invalid chord polynomial");
        require(m.normal_select>=0.f&&m.normal_select<=1.f&&(!(m.normal_select||m.normal_guard)||
                (m.levels&&m.reach<=3.5f&&!m.crease&&!m.modal&&!m.apron&&!m.atlas)),
                "Normal selection needs unmodified tiled moments");
        require(m.normal_guard>=0.f&&m.normal_guard<=1.f&&(!m.normal_guard||
                (m.coherence<=.85f&&!m.cross_mass&&!m.order&&!m.transport)),
                "Interval certificate needs the ordinary coherence check");
        require(!m.crease||(m.levels&&m.reach<=3.5f&&!m.apron&&m.crease_turn>.0001f&&m.crease_noise>.0001f&&
                m.crease_gain>=-2.f&&m.crease_gain<=2.f&&m.crease_skew>=0&&m.crease_skew<=1&&m.crease_clip>=.01f&&m.crease_clip<=1.f&&
                m.crease_bias>=-1.f&&m.crease_bias<=1.f),"Invalid two-plane envelope");
        require(!m.layers||((m.visible>0||m.guard>0)&&m.layer_air>=0&&m.layer_gain>0&&m.layer_scale>.001f&&
                m.layer_eye>=0&&m.layer_eye<=1&&m.layer_views>.001f&&m.layer_span>.001f&&
                m.layer_back>=0&&m.layer_back<=1&&m.layer_arc>.001f&&m.layer_diffuse>=0&&m.layer_diffuse<=1&&
                m.layer_shift>=0&&m.layer_shift<=2),"Invalid layer model");
        require(!m.light_steps||(m.light_steps>=1&&m.light_steps<=4&&(m.visible>0||m.guard>0)&&
                m.light_groups>=1&&m.light_groups<=3&&(m.light_taps==5||m.light_taps==3||m.light_taps==1)&&
                m.light_robust>.01f&&m.light_stride>0&&m.light_noise>.01f&&m.light_gain>=0&&m.light_gain<=2&&
                m.light_veto>=0&&m.light_mass>=0&&m.light_limit>0&&m.light_dc>=0&&m.light_dc<=1),
                "Invalid radiometric alignment");
        require(!m.sphere_levels||(m.levels&&m.levelset&&!m.flux&&m.sphere_levels>0&&m.sphere_levels<=4&&
            (m.sphere_step==2||m.sphere_step==4)&&m.sphere_grow>=0&&m.sphere_grow<=3&&
            m.sphere_bend>=0&&m.sphere_bend<=2&&m.sphere_limit>0&&m.sphere_limit<=2&&
            m.sphere_support>.00001f&&m.sphere_penalty>=0&&m.sphere_mismatch>=0&&
            m.sphere_lock>m.sphere_support&&m.sphere_cos>=0&&m.sphere_cos<1&&m.sphere_mix>=0&&
            m.sphere_mix<=1),"A sphere extension needs valid grid scales and surface visibility tests");
        require(!m.levelset||((m.flux>0||m.sphere_levels>0)&&m.level_mask>=0&&m.level_band>.001f&&m.level_views>=0&&
             m.level_face>=0&&m.level_face<=1&&m.level_angle>=0&&m.level_color>.01f&&m.level_gradient>=0&&
             m.level_free>=0&&m.level_scale>.01f&&m.level_clip>.01f&&m.level_soft>=0&&m.level_soft<=1&&
             m.level_mass>.01f&&!m.panels&&!m.extrapolate),"Invalid surface visibility options");
        require(!m.flux||(m.levels&&m.flux>0&&m.flux<=320&&m.flux_filter>=0&&m.flux_filter<=16&&
             m.flux_grow>=0&&m.flux_grow<=5&&m.flux_pin>0&&m.flux_gain>=0&&m.flux_base>=0&&m.flux_base<=1&&
             m.flux_soft>=0&&m.flux_soft<=1&&m.flux_width>.1f&&m.flux_band>.1f&&m.flux_sor>0&&m.flux_sor<1.99f&&
             m.flux_support>0&&m.flux_erode>=0&&m.flux_leak>.00001f&&m.flux_air>=0&&m.flux_inner>=0&&
             (!m.flux_inner||o.foreground)&&m.flux_retain>=0&&m.flux_retain<=1),"Invalid flux reconstruction");
        require(m.reproduce>=0&&m.reproduce<=16&&m.repro_min>.01f&&m.repro_sigma>.01f&&
                m.repro_mix>=0&&m.repro_mix<=1&&m.repro_base>=0&&m.repro_base<=1&&m.repro_weak>=0&&
                m.repro_weak<=1&&m.repro_ridge>=.0001f&&m.repro_ridge<=20&&m.repro_limit>.01f&&
                m.repro_erode>=0&&m.repro_retain>=0&&m.repro_retain<=1.2f,"Invalid affine reproduction");
        require(m.harmonic>=0&&m.harmonic<=100&&m.inner>0&&m.inner<=40&&m.clip>.1f&&m.pin>0&&
            m.share>=0&&m.share<=1&&m.leak>=0&&m.sor>.01f&&m.sor<1.85f&&m.coverage>.001f&&
            m.coverage<=1&&m.preserve>=0&&m.preserve<=1&&m.soft_pin>=0&&m.erode>0&&m.erode<1,
            "Invalid harmonic continuation settings");
        require(m.transport>=0&&m.transport<=32&&m.flow>=0&&m.flow<=1.5f&&m.flow_angle>=-1&&m.flow_angle<1&&
            m.flow_min>=0&&m.flow_band>.01f,"Invalid field transport settings");
        require(m.facing>=0&&m.facing<1&&m.diversity>=0&&m.votes>=0&&m.clean>=0&&m.tighten>=0&&m.tighten<=4&&
            m.visibility_band>=.15f&&m.visibility_band<=4&&m.shape>=0&&m.shape<=2&&m.shape_spread>.1f&&m.shape_band>.05f&&
            m.shape_angle>.01f&&m.shape_radius>0&&m.shape_radius<=7&&m.shape_passes>=1&&m.shape_passes<=10&&m.refine>=0&&
            m.extrapolate>=0&&m.extrapolate<=8&&m.photos>=0&&m.photos<=32,"Invalid oriented field parameters");
    }
    require(o.gs_step<=32,"Excessive raster stride");
}
inline Options parse(const vector<string>& argv) {
    int argc=int(argv.size());
    Options o;bool custom_step=false;
    for(int i=1;i<argc;++i){
        string a=argv[i];
        auto val=[&](){ require(i+1<argc,"Missing value for "+a); return string(argv[++i]); };
        auto integer=[&]() {
            auto s=val();
            try {
                size_t n=0;int x=std::stoi(s,&n);
                if(n==s.size())return x;
            }catch(const std::exception&){}
            throw std::runtime_error("Expected an integer after "+a);
        };
        auto real=[&]() {
            auto s=val();
            try{
                size_t n=0;float x=std::stof(s,&n);
                if(n==s.size() && std::isfinite(x))return x;
            }catch(const std::exception&){}
            throw std::runtime_error("Expected a finite number after "+a);
        };
        if(a=="--input")o.input=val();
        else if(a=="--from-gs")o.from_gs=val();
        else if(a=="--out")o.out=val();
        else if(a=="--moments")o.moments.enabled=1;
        else if(a=="--key-passes")o.keypatch.passes=integer();
        else if(a=="--key-neighbors")o.keypatch.neighbors=integer();
        else if(a=="--key-radius")o.keypatch.radius=integer();
        else if(a=="--key-step")o.keypatch.step=real();
        else if(a=="--key-limit")o.keypatch.limit=real();
        else if(a=="--key-cut")o.keypatch.cut=real();
        else if(a=="--key-noise")o.keypatch.noise=real();
        else if(a=="--key-angle")o.keypatch.angle=real();
        else if(a=="--key-loss")o.keypatch.loss=real();
        else if(a=="--key-gain")o.keypatch.gain=real();
        else if(a=="--key-boost")o.keypatch.boost=real();
        else if(a=="--cal-planes")o.cal_planes=integer();
        else if(a=="--cal-split")o.cal_split=integer();
        else if(a=="--cal-thick")o.cal_thick=real();
        else if(a=="--cal-width")o.cal_width=real();
        else if(a=="--cal-join")o.cal_join=real();
        else if(a=="--cal-flat")o.cal_flat=real();
        else if(a=="--cal-iterations")o.cal_iterations=integer();
        else if(a=="--cal-budget")o.cal_budget=integer();
        else if(a=="--cal-rounds")o.cal_rounds=integer();
        else if(a=="--cal-square")o.cal_square=real();
        else if(a=="--refit")o.refit=integer();
        else if(a=="--cal-modes")o.cal_modes=integer();
        else if(a=="--cal-unit")o.cal_unit=real();
        else if(a=="--angular-prior")o.angular_prior=true;
        else if(a=="--cal-frame")o.cal_frame=real();
        else if(a=="--cal-clip")o.cal_clip=real();
        else if(a=="--cal-center")o.cal_center=real();
        else if(a=="--cal-uncertainty")o.cal_uncertainty=real();
        else if(a=="--cal-support")o.cal_support=real();
        else if(a=="--cal-couple")o.cal_couple=real();
        else if(a=="--cal-chain")o.cal_chain=real();
        else if(a=="--cal-rate")o.cal_rate=real();
        else if(a=="--cal-mount")o.cal_mount=real();
        else if(a=="--cal-local")o.cal_local=integer();
        else if(a=="--cal-drift")o.cal_drift=real();
        else if(a=="--cal-residual")o.cal_residual=real();
        else if(a=="--cal-exclude")o.cal_exclude=real();
        else if(a=="--cal-delete")o.cal_delete=real();
        else if(a=="--cal-irls")o.cal_irls=real();
        else if(a=="--cal-speed")o.cal_speed=real();
        else if(a=="--cal-field")o.cal_field=real();
        else if(a=="--cal-flags")o.cal_flags=integer();
        else if(a=="--cal-pose")o.cal_pose=real();
        else if(a=="--cal-lens")o.cal_lens=real();
        else if(a=="--cal-row")o.cal_row=real();
        else if(a=="--cal-loss")o.cal_loss=real();
        else if(a=="--cal-pin")o.cal_pin=real();
        else if(a=="--track-warp")o.film_weight=real();
        else if(a=="--track-terms")o.film_terms=integer();
        else if(a=="--track-prior")o.film_prior=real();
        else if(a=="--track-limit")o.film_limit=real();
        else if(a=="--fuse-alpha")o.foreground=std::make_shared<vector<unsigned char>>();
        else if(a=="--apron")o.moments.apron=real();
        else if(a=="--margin")o.moments.margin=real();
        else if(a=="--limit")o.moments.limit=real();
        else if(a=="--apron-weight")o.moments.bridge=real();
        else if(a=="--soften")o.moments.soften=real();
        else if(a=="--shrink")o.moments.shrink=real();
        else if(a=="--retain-weight")o.moments.retain=real();
        else if(a=="--parallax-step")o.info.bracket=real();
        else if(a=="--parallax-anchor")o.info.anchor=real();
        else if(a=="--parallax-adjust")o.info.adjust=real();
        else if(a=="--parallax-certainty")o.info.certainty=real();
        else if(a=="--parallax-robust")o.info.robust=real();
        else if(a=="--parallax-weight")o.info.weight=real();
        else if(a=="--directional")o.info.mode=integer();
        else if(a=="--patch-range")o.info.range=real();
        else if(a=="--patch-floor")o.info.floor=real();
        else if(a=="--patch-flat")o.info.flat=real();
        else if(a=="--patch-direction")o.info.power=real();
        else if(a=="--packed-stereo")o.moments.packed=1;
        else if(a=="--rim")o.moments.rim=integer();
        else if(a=="--rim-bright")o.moments.bright=real();
        else if(a=="--rim-sight")o.moments.sight=real();
        else if(a=="--rim-gate")o.moments.gate=real();
        else if(a=="--rim-offset")o.moments.offset=real();
        else if(a=="--rim-veto")o.moments.veto=real();
        else if(a=="--rim-stitch")o.moments.stitch=real();
        else if(a=="--rim-outlier")o.moments.outlier=real();
        else if(a=="--panels")o.moments.panels=integer();
        else if(a=="--reach-steps")o.moments.reach_steps=integer();
        else if(a=="--reach-trials")o.moments.reach_trials=integer();
        else if(a=="--reach-decay")o.moments.reach_decay=real();
        else if(a=="--reach-occlude")o.moments.reach_occlude=real();
        else if(a=="--reach-power")o.moments.reach_power=real();
        else if(a=="--paint")o.moments.paint=integer();
        else if(a=="--chart-radius")o.moments.chart_radius=real();
        else if(a=="--chart-noise")o.moments.chart_noise=real();
        else if(a=="--chart-min")o.moments.chart_min=real();
        else if(a=="--chart-repeat")o.moments.chart_repeat=real();
        else if(a=="--chart-veto")o.moments.chart_veto=real();
        else if(a=="--chart-confirm")o.moments.chart_confirm=real();
        else if(a=="--chart-exponent")o.moments.chart_exponent=real();
        else if(a=="--paint-rgb")o.moments.paint_rgb=real();
        else if(a=="--paint-gradient")o.moments.paint_gradient=real();
        else if(a=="--paint-angle")o.moments.paint_angle=real();
        else if(a=="--paint-affinity")o.moments.paint_affinity=real();
        else if(a=="--paint-decay")o.moments.paint_decay=real();
        else if(a=="--paint-care")o.moments.paint_care=real();
        else if(a=="--paint-expand")o.moments.paint_expand=real();
        else if(a=="--panel-outward")o.moments.panel_outward=real();
        else if(a=="--panel-mode")o.moments.panel_mode=integer();
        else if(a=="--panel-gap")o.moments.panel_gap=integer();
        else if(a=="--panel-budget")o.moments.panel_budget=integer();
        else if(a=="--panel-min")o.moments.panel_min=real();
        else if(a=="--panel-sigma")o.moments.panel_sigma=real();
        else if(a=="--panel-extent")o.moments.panel_extent=real();
        else if(a=="--panel-cell")o.moments.panel_cell=real();
        else if(a=="--panel-mass")o.moments.panel_mass=real();
        else if(a=="--panel-sight")o.moments.panel_sight=real();
        else if(a=="--panel-guard")o.moments.panel_guard=real();
        else if(a=="--panel-relax")o.moments.panel_relax=real();
        else if(a=="--panel-core")o.moments.panel_core=real();
        else if(a=="--panel-blend")o.moments.panel_blend=real();
        else if(a=="--panel-limit")o.moments.panel_limit=real();
        else if(a=="--panel-depth")o.moments.panel_depth=real();
        else if(a=="--structure")o.moments.structure=integer();
        else if(a=="--form-steps")o.moments.form_steps=integer();
        else if(a=="--form-arm")o.moments.form_arm=real();
        else if(a=="--form-span")o.moments.form_span=real();
        else if(a=="--form-sigma")o.moments.form_sigma=real();
        else if(a=="--form-limit")o.moments.form_limit=real();
        else if(a=="--form-height")o.moments.form_height=real();
        else if(a=="--form-noise")o.moments.form_noise=real();
        else if(a=="--form-radius")o.moments.form_radius=real();
        else if(a=="--form-protect")o.moments.form_protect=real();
        else if(a=="--form-precision")o.moments.form_precision=real();
        else if(a=="--form-evidence")o.moments.form_evidence=real();
        else if(a=="--form-gain")o.moments.form_gain=real();
        else if(a=="--parent")o.moments.pyramid=integer();
        else if(a=="--parent-weak")o.moments.recover=real();
        else if(a=="--parent-radius")o.moments.radius2=real();
        else if(a=="--parent-span")o.moments.span2=real();
        else if(a=="--parent-band")o.moments.band2=real();
        else if(a=="--parent-mass")o.moments.mass2=real();
        else if(a=="--parent-mix")o.moments.crossfade=real();
        else if(a=="--parent-align")o.moments.reliable=real();
        else if(a=="--parent-min")o.moments.cut2=real();
        else if(a=="--parent-veto")o.moments.carve=real();
        else if(a=="--affine")o.moments.affine=integer();
        else if(a=="--affine-soft")o.moments.affine_soft=real();
        else if(a=="--affine-pin")o.moments.affine_pin=real();
        else if(a=="--affine-loss")o.moments.affine_loss=real();
        else if(a=="--affine-sor")o.moments.affine_sor=real();
        else if(a=="--affine-align")o.moments.affine_align=real();
        else if(a=="--affine-min")o.moments.affine_min=real();
        else if(a=="--affine-span")o.moments.affine_span=real();
        else if(a=="--affine-band")o.moments.affine_band=real();
        else if(a=="--affine-mix")o.moments.affine_mix=real();
        else if(a=="--sphere-levels")o.moments.sphere_levels=integer();
        else if(a=="--sphere-step")o.moments.sphere_step=integer();
        else if(a=="--sphere-grow")o.moments.sphere_grow=integer();
        else if(a=="--sphere-bend")o.moments.sphere_bend=real();
        else if(a=="--sphere-limit")o.moments.sphere_limit=real();
        else if(a=="--sphere-support")o.moments.sphere_support=real();
        else if(a=="--sphere-penalty")o.moments.sphere_penalty=real();
        else if(a=="--sphere-mismatch")o.moments.sphere_mismatch=real();
        else if(a=="--sphere-lock")o.moments.sphere_lock=real();
        else if(a=="--sphere-cos")o.moments.sphere_cos=real();
        else if(a=="--sphere-mix")o.moments.sphere_mix=real();
        else if(a=="--flux")o.moments.flux=integer();
        else if(a=="--axial")o.moments.axial=real();
        else if(a=="--axial-loss")o.moments.axial_loss=real();
        else if(a=="--axial-weight")o.moments.axial_weight=real();
        else if(a=="--axial-anchor")o.moments.axial_anchor=real();
        else if(a=="--order")o.moments.order=integer();
        else if(a=="--order-axis")o.moments.order_axis=real();
        else if(a=="--order-floor")o.moments.order_floor=real();
        else if(a=="--order-cos")o.moments.order_cos=real();
        else if(a=="--order-pin")o.moments.order_pin=real();
        else if(a=="--order-limit")o.moments.order_limit=real();
        else if(a=="--contour-parent")o.moments.contour_parent=real();
        else if(a=="--contour-tie")o.moments.contour_tie=real();
        else if(a=="--contour")o.moments.contour=integer();
        else if(a=="--contour-start")o.moments.contour_start=integer();
        else if(a=="--contour-mixed")o.moments.contour_mixed=real();
        else if(a=="--contour-penalty")o.moments.contour_penalty=real();
        else if(a=="--cross-mass")o.moments.cross_mass=real();
        else if(a=="--cross-floor")o.moments.cross_floor=real();
        else if(a=="--cross-alignment")o.moments.cross_alignment=real();
        else if(a=="--cross-average")o.moments.cross_average=real();
        else if(a=="--parallax-pairs")o.moments.parallax_pairs=1;
        else if(a=="--pair-noise")o.moments.pair_noise=real();
        else if(a=="--pair-scale")o.moments.pair_scale=real();
        else if(a=="--pair-shift")o.moments.pair_shift=real();
        else if(a=="--pair-release")o.moments.pair_release=real();
        else if(a=="--returns")o.moments.returns=1;
        else if(a=="--jet")o.moments.jet=integer();
        else if(a=="--jet-jump")o.moments.jet_jump=integer();
        else if(a=="--jet-span")o.moments.jet_span=real();
        else if(a=="--jet-band")o.moments.jet_band=real();
        else if(a=="--jet-exog")o.moments.jet_exog=real();
        else if(a=="--jet-flat")o.moments.jet_flat=real();
        else if(a=="--jet-ridge")o.moments.jet_ridge=real();
        else if(a=="--jet-views")o.moments.jet_views=real();
        else if(a=="--jet-tilt")o.moments.jet_tilt=real();
        else if(a=="--jet-limit")o.moments.jet_limit=real();
        else if(a=="--jet-step")o.moments.jet_step=real();
        else if(a=="--jet-side")o.moments.jet_side=real();
        else if(a=="--return-air")o.moments.return_air=real();
        else if(a=="--return-views")o.moments.return_views=real();
        else if(a=="--return-span")o.moments.return_span=real();
        else if(a=="--return-mass")o.moments.return_mass=real();
        else if(a=="--return-face")o.moments.return_face=real();
        else if(a=="--return-radius")o.moments.return_radius=real();
        else if(a=="--return-gain")o.moments.return_gain=real();
        else if(a=="--return-shift")o.moments.return_shift=real();
        else if(a=="--return-release")o.moments.return_release=real();
        else if(a=="--return-cut")o.moments.return_cut=real();
        else if(a=="--vicinity")o.moments.vicinity=1;
        else if(a=="--vicinity-gain")o.moments.vicinity_gain=real();
        else if(a=="--vicinity-radius")o.moments.vicinity_radius=real();
        else if(a=="--vicinity-band")o.moments.vicinity_band=real();
        else if(a=="--vicinity-angle")o.moments.vicinity_angle=real();
        else if(a=="--vicinity-views")o.moments.vicinity_views=real();
        else if(a=="--vicinity-focus")o.moments.vicinity_focus=real();
        else if(a=="--vicinity-cut")o.moments.vicinity_cut=real();
        else if(a=="--vicinity-air")o.moments.vicinity_air=real();
        else if(a=="--vicinity-move")o.moments.vicinity_move=real();
        else if(a=="--vicinity-weight")o.moments.vicinity_weight=real();
        else if(a=="--witness")o.moments.witness=1;
        else if(a=="--witness-views")o.moments.witness_views=real();
        else if(a=="--witness-angle")o.moments.witness_angle=real();
        else if(a=="--witness-weight")o.moments.witness_weight=real();
        else if(a=="--witness-face")o.moments.witness_face=real();
        else if(a=="--witness-gain")o.moments.witness_gain=real();
        else if(a=="--witness-air")o.moments.witness_air=real();
        else if(a=="--witness-tilt")o.moments.witness_tilt=real();
        else if(a=="--witness-anchor")o.moments.witness_anchor=real();
        else if(a=="--witness-regular")o.moments.witness_regular=real();
        else if(a=="--witness-scale")o.moments.witness_scale=real();
        else if(a=="--probe")o.moments.probe=1;
        else if(a=="--probe-world")o.moments.probe_world=real();
        else if(a=="--probe-image")o.moments.probe_image=real();
        else if(a=="--probe-peak")o.moments.probe_peak=real();
        else if(a=="--probe-occlusion")o.moments.probe_occlusion=real();
        else if(a=="--atlas")o.moments.atlas=1;
        else if(a=="--radial-fit")o.moments.radial_fit=1;
        else if(a=="--radial-raw")o.moments.radial_raw=real();
        else if(a=="--radial-mass")o.moments.radial_mass=real();
        else if(a=="--radial-gain")o.moments.radial_gain=real();
        else if(a=="--radial-ridge")o.moments.radial_ridge=real();
        else if(a=="--radial-clip")o.moments.radial_clip=real();
        else if(a=="--radial-contrast")o.moments.radial_contrast=real();
        else if(a=="--atlas-gain")o.moments.atlas_gain=real();
        else if(a=="--atlas-width")o.moments.atlas_width=real();
        else if(a=="--atlas-band")o.moments.atlas_band=real();
        else if(a=="--atlas-range")o.moments.atlas_range=real();
        else if(a=="--atlas-conf")o.moments.atlas_conf=real();
        else if(a=="--atlas-support")o.moments.atlas_support=real();
        else if(a=="--atlas-compress")o.moments.atlas_compress=real();
        else if(a=="--atlas-align")o.moments.atlas_align=real();
        else if(a=="--atlas-clip")o.moments.atlas_clip=real();
        else if(a=="--contact")o.moments.contact=integer();
        else if(a=="--contact-fit")o.moments.contact_fit=real();
        else if(a=="--contact-slope")o.moments.contact_slope=real();
        else if(a=="--contact-min")o.moments.contact_min=real();
        else if(a=="--contact-plane")o.moments.contact_plane=real();
        else if(a=="--contact-clip")o.moments.contact_clip=real();
        else if(a=="--contact-rate")o.moments.contact_rate=real();
        else if(a=="--contact-hold")o.moments.contact_hold=real();
        else if(a=="--contact-anchor")o.moments.contact_anchor=real();
        else if(a=="--contact-conf")o.moments.contact_conf=real();
        else if(a=="--contact-band")o.moments.contact_band=real();
        else if(a=="--contact-center")o.moments.contact_center=real();
        else if(a=="--modal")o.moments.modal=1;
        else if(a=="--normal-integral")o.moments.primitive=real();
        else if(a=="--integral-core")o.moments.primitive_core=real();
        else if(a=="--normal-chord")o.moments.normal_chord=real();
        else if(a=="--chord-decay")o.moments.chord_decay=real();
        else if(a=="--chord-flat")o.moments.chord_flat=real();
        else if(a=="--chord-shape")o.moments.chord_shape=real();
        else if(a=="--normal-select")o.moments.normal_select=real();
        else if(a=="--normal-guard")o.moments.normal_guard=real();
        else if(a=="--modal-space")o.moments.modal_space=real();
        else if(a=="--modal-depth")o.moments.modal_depth=real();
        else if(a=="--modal-mass")o.moments.modal_mass=real();
        else if(a=="--modal-order")o.moments.modal_order=real();
        else if(a=="--modal-gain")o.moments.modal_gain=real();
        else if(a=="--modal-turn")o.moments.modal_turn=real();
        else if(a=="--modal-flat")o.moments.modal_flat=real();
        else if(a=="--modal-clip")o.moments.modal_clip=real();
        else if(a=="--crease")o.moments.crease=1;
        else if(a=="--crease-turn")o.moments.crease_turn=real();
        else if(a=="--crease-noise")o.moments.crease_noise=real();
        else if(a=="--crease-gain")o.moments.crease_gain=real();
        else if(a=="--crease-skew")o.moments.crease_skew=real();
        else if(a=="--crease-clip")o.moments.crease_clip=real();
        else if(a=="--crease-bias")o.moments.crease_bias=real();
        else if(a=="--layers")o.moments.layers=1;
        else if(a=="--layer-air")o.moments.layer_air=real();
        else if(a=="--layer-gain")o.moments.layer_gain=real();
        else if(a=="--layer-scale")o.moments.layer_scale=real();
        else if(a=="--layer-eye")o.moments.layer_eye=real();
        else if(a=="--layer-views")o.moments.layer_views=real();
        else if(a=="--layer-span")o.moments.layer_span=real();
        else if(a=="--layer-back")o.moments.layer_back=real();
        else if(a=="--layer-arc")o.moments.layer_arc=real();
        else if(a=="--layer-diffuse")o.moments.layer_diffuse=real();
        else if(a=="--layer-shift")o.moments.layer_shift=real();
        else if(a=="--light-steps")o.moments.light_steps=integer();
        else if(a=="--light-groups")o.moments.light_groups=integer();
        else if(a=="--light-taps")o.moments.light_taps=integer();
        else if(a=="--light-stride")o.moments.light_stride=real();
        else if(a=="--light-dc")o.moments.light_dc=real();
        else if(a=="--light-robust")o.moments.light_robust=real();
        else if(a=="--light-noise")o.moments.light_noise=real();
        else if(a=="--light-gain")o.moments.light_gain=real();
        else if(a=="--light-limit")o.moments.light_limit=real();
        else if(a=="--light-veto")o.moments.light_veto=real();
        else if(a=="--light-mass")o.moments.light_mass=real();
        else if(a=="--levelset")o.moments.levelset=1;
        else if(a=="--level-mask")o.moments.level_mask=real();
        else if(a=="--level-band")o.moments.level_band=real();
        else if(a=="--level-views")o.moments.level_views=real();
        else if(a=="--level-face")o.moments.level_face=real();
        else if(a=="--level-angle")o.moments.level_angle=real();
        else if(a=="--level-color")o.moments.level_color=real();
        else if(a=="--level-gradient")o.moments.level_gradient=real();
        else if(a=="--level-free")o.moments.level_free=real();
        else if(a=="--level-scale")o.moments.level_scale=real();
        else if(a=="--level-clip")o.moments.level_clip=real();
        else if(a=="--level-soft")o.moments.level_soft=real();
        else if(a=="--level-mass")o.moments.level_mass=real();
        else if(a=="--flux-grow")o.moments.flux_grow=integer();
        else if(a=="--flux-filter")o.moments.flux_filter=integer();
        else if(a=="--flux-pin")o.moments.flux_pin=real();
        else if(a=="--flux-gain")o.moments.flux_gain=real();
        else if(a=="--flux-base")o.moments.flux_base=real();
        else if(a=="--flux-soft")o.moments.flux_soft=real();
        else if(a=="--flux-width")o.moments.flux_width=real();
        else if(a=="--flux-air")o.moments.flux_air=real();
        else if(a=="--flux-inner")o.moments.flux_inner=real();
        else if(a=="--flux-band")o.moments.flux_band=real();
        else if(a=="--flux-support")o.moments.flux_support=real();
        else if(a=="--flux-erode")o.moments.flux_erode=real();
        else if(a=="--flux-leak")o.moments.flux_leak=real();
        else if(a=="--flux-retain")o.moments.flux_retain=real();
        else if(a=="--flux-sor")o.moments.flux_sor=real();
        else if(a=="--reproduce")o.moments.reproduce=integer();
        else if(a=="--repro-min")o.moments.repro_min=real();
        else if(a=="--repro-sigma")o.moments.repro_sigma=real();
        else if(a=="--repro-mix")o.moments.repro_mix=real();
        else if(a=="--repro-weak")o.moments.repro_weak=real();
        else if(a=="--repro-ridge")o.moments.repro_ridge=real();
        else if(a=="--repro-erode")o.moments.repro_erode=real();
        else if(a=="--repro-base")o.moments.repro_base=real();
        else if(a=="--repro-limit")o.moments.repro_limit=real();
        else if(a=="--repro-retain")o.moments.repro_retain=real();
        else if(a=="--harmonic")o.moments.harmonic=integer();
        else if(a=="--harmonic-inner")o.moments.inner=integer();
        else if(a=="--harmonic-clip")o.moments.clip=real();
        else if(a=="--harmonic-pin")o.moments.pin=real();
        else if(a=="--harmonic-share")o.moments.share=real();
        else if(a=="--harmonic-leak")o.moments.leak=real();
        else if(a=="--harmonic-sor")o.moments.sor=real();
        else if(a=="--harmonic-cover")o.moments.coverage=real();
        else if(a=="--harmonic-preserve")o.moments.preserve=real();
        else if(a=="--harmonic-erode")o.moments.erode=real();
        else if(a=="--harmonic-weak")o.moments.soft_pin=real();
        else if(a=="--transport")o.moments.transport=integer();
        else if(a=="--flow")o.moments.flow=real();
        else if(a=="--flow-angle")o.moments.flow_angle=real();
        else if(a=="--flow-min")o.moments.flow_min=real();
        else if(a=="--flow-band")o.moments.flow_band=real();
        else if(a=="--moment-facing")o.moments.facing=real();
        else if(a=="--moment-diversity")o.moments.diversity=real();
        else if(a=="--moment-votes")o.moments.votes=real();
        else if(a=="--moment-clean")o.moments.clean=real();
        else if(a=="--moment-tighten")o.moments.tighten=real();
        else if(a=="--moment-visibility-band")o.moments.visibility_band=real();
        else if(a=="--moment-shape")o.moments.shape=real();
        else if(a=="--moment-shape-spread")o.moments.shape_spread=real();
        else if(a=="--moment-shape-band")o.moments.shape_band=real();
        else if(a=="--moment-shape-angle")o.moments.shape_angle=real();
        else if(a=="--moment-shape-radius")o.moments.shape_radius=integer();
        else if(a=="--moment-shape-passes")o.moments.shape_passes=integer();
        else if(a=="--moment-shape-mode")o.moments.shape_mode=integer();
        else if(a=="--moment-refine")o.moments.refine=integer();
        else if(a=="--moment-anchor")o.moments.anchor=real();
        else if(a=="--moment-curvature")o.moments.curvature=real();
        else if(a=="--moment-plane-range")o.moments.plane_range=real();
        else if(a=="--moment-extrapolate")o.moments.extrapolate=integer();
        else if(a=="--moment-scale")o.moments.scale=real();
        else if(a=="--moment-cut")o.moments.cut=real();
        else if(a=="--moment-extend")o.moments.extend=real();
        else if(a=="--moment-cap")o.moments.cap=real();
        else if(a=="--moment-photometry")o.moments.photometry=real();
        else if(a=="--moment-photo-window")o.moments.photo_window=real();
        else if(a=="--moment-photo-quality")o.moments.photo_quality=real();
        else if(a=="--moment-photo-radius")o.moments.photo_radius=real();
        else if(a=="--moment-photos")o.moments.photos=integer();
        else if(a=="--moment-views")o.moments.views=integer();
        else if(a=="--moment-radius")o.moments.radius=integer();
        else if(a=="--moment-passes")o.moments.passes=integer();
        else if(a=="--moment-mode")o.moments.mode=integer();
        else if(a=="--moment-levels")o.moments.levels=integer();
        else if(a=="--moment-spread")o.moments.spread=real();
        else if(a=="--moment-band")o.moments.band=real();
        else if(a=="--moment-reach")o.moments.reach=real();
        else if(a=="--moment-smooth")o.moments.smooth=real();
        else if(a=="--moment-strength")o.moments.strength=real();
        else if(a=="--moment-coherence")o.moments.coherence=real();
        else if(a=="--moment-rejection")o.moments.rejection=real();
        else if(a=="--moment-balance")o.moments.balance=real();
        else if(a=="--moment-minimum")o.moments.minimum=real();
        else if(a=="--moment-weight")o.moments.weight=real();
        else if(a=="--moment-visible")o.moments.visible=real();
        else if(a=="--moment-guard")o.moments.guard=real();
        else if(a=="--moment-fill")o.moments.fill=real();
        else if(a=="--moment-bend")o.moments.bend=real();
        else if(a=="--moment-edge")o.moments.edge=real();
        else if(a=="--moment-weak")o.moments.weak=real();

        else if(a=="--images")o.images=val();
        else if(a=="--evidence")o.evidence=val();
        else if(a=="--hold")o.hold=integer();
        else if(a=="--threads")o.threads=integer();
        else if(a=="--nsrc")o.nsrc=integer();
        else if(a=="--ncheck")o.ncheck=integer();
        else if(a=="--scale")o.scale=integer();
        else if(a=="--zmin")o.zmin=real();
        else if(a=="--zmax")o.zmax=real();
        else if(a=="--voxel")o.voxel=real();
        else if(a=="--trunc")o.trunc=real();
        else if(a=="--free")o.free_weight=real();
        else if(a=="--falloff")o.falloff=real();
        else if(a=="--min-weight")o.min_weight=integer();
        else if(a=="--coarse")o.coarse=integer();
        else if(a=="--mid")o.mid=integer();
        else if(a=="--fine")o.fine=integer();
        else if(a=="--votes")o.votes=integer();
        else if(a=="--tolerance")o.tolerance=real();
        else if(a=="--photo")o.photo=real();
        else if(a=="--refine")o.refine=real();
        else if(a=="--dump-depth")o.dump_depth=true;
        else if(a=="--replay")o.replay=val();
        else if(a=="--gs")o.gs=val();
        else if(a=="--pitch")o.pitch=real();
        else if(a=="--splat-trunc")o.splat_trunc=real();
        else if(a=="--sigma")o.sigma=real();
        else if(a=="--opacity")o.opacity=real();
        else if(a=="--fit")o.fit=integer();
        else if(a=="--raster-batch")o.raster_batch=integer();
        else if(a=="--gs-step"){o.gs_step=integer();custom_step=true;}
        else if(a=="--export-gs")o.export_gs=true;
        else if(a=="--complete")o.complete=integer();
        else if(a=="--smooth")o.smooth=integer();
        else if(a=="--gravity")o.gravity=integer();
        else if(a=="--fill-weight")o.fill_weight=real();
        else if(a=="--z-distance")o.z_distance=true;
        else if(a=="--window")o.window=real();
        else if(a=="--contrast")o.contrast=real();
        else if(a=="--stream")o.stream=true;
        else if(a=="--consensus")o.consensus=integer();
        else if(a=="--geo-gain")o.geo_gain=real();
        else if(a=="--min-component")o.min_component=integer();
        else if(a=="--relax")o.relax=integer();
        else if(a=="--gs-weight")o.gs_weight=real();
        else if(a=="--compact")o.compact=true;
        else if(a=="--corners")o.corners=integer();
        else if(a=="--support")o.support=real();
        else if(a=="--tail")o.tail=real();
        else if(a=="--field-gain")o.field_gain=real();
        else if(a=="--field-min")o.field_min=real();
        else if(a=="--seed-weight")o.seed_weight=integer();
        else if(a=="--dense")o.dense=integer();
        else if(a=="--local")o.local=integer();
        else if(a=="--parallax")o.parallax=real();
        else if(a=="--standard-png"){o.fast_png=false;o.merge_png=false;o.gpu_png=0;}
        else if(a=="--preload")o.preload=integer();
        else if(a=="--sub-png")o.sub_png=true;
        else if(a=="--audit-png")o.audit_png=true;
        else if(a=="--fast-png")o.fast_png=true;
        else if(a=="--overlap")o.overlap=true;
        else if(a=="--footprint")o.footprint=integer();
        else if(a=="--photo-fit")o.photo_fit=integer();
        else if(a=="--photo-reg")o.photo_reg=real();
        else if(a=="--photo-radius")o.photo_radius=real();
        else if(a=="--photo-tilt")o.photo_tilt=real();
        else if(a=="--center-patch")o.center_patch=true;
        else if(a=="--confidence")o.confidence=real();
        else if(a=="--adapt")o.adapt=real();
        else if(a=="--field-alpha")o.field_alpha=real();
        else if(a=="--coherence")o.coherence=real();
        else if(a=="--retain")o.retain=real();
        else if(a=="--prior-level")o.prior_level=integer();
        else if(a=="--retain-votes")o.retain_votes=integer();
        else if(a=="--retain-tol")o.retain_tol=real();
        else if(a=="--retain-mode")o.retain_mode=integer();
        else if(a=="--nvjpeg")o.nvjpeg=integer();
        else if(a=="--ray-graph")o.ray_graph=true;
        else if(a=="--graph-tracks")o.graph_tracks=real();
        else if(a=="--graph-depth")o.graph_depth=real();
        else if(a=="--ray-expand")o.ray_expand=real();
        else if(a=="--pose-only")o.pose_only=true;
        else if(a=="--use-tracks")o.pose_only=false;
        else if(a=="--map-tracks")o.map_tracks=true;
        else if(a=="--planes")o.planes=integer();
        else if(a=="--hint")o.hint=real();
        else if(a=="--ground")o.ground=integer();
        else if(a=="--ground-threshold")o.ground_threshold=real();
        else if(a=="--pavement")o.pavement=integer();
        else if(a=="--pavement-views")o.pavement_views=integer();
        else if(a=="--pavement-join")o.pavement_join=integer();
        else if(a=="--pavement-band")o.pavement_band=real();
        else if(a=="--pavement-hit")o.pavement_hit=real();
        else if(a=="--pavement-through")o.pavement_through=real();
        else if(a=="--pavement-shift")o.pavement_shift=real();
        else if(a=="--pavement-clip")o.pavement_clip=real();
        else if(a=="--ground-weight")o.ground_weight=real();
        else if(a=="--ground-cos")o.ground_cos=real();
        else if(a=="--ground-splat")o.ground_splat=integer();
        else if(a=="--ground-sigma")o.ground_sigma=real();
        else if(a=="--births")o.births=integer();
        else if(a=="--birth-mode")o.birth_mode=integer();
        else if(a=="--birth-mass")o.birth_mass=real();
        else if(a=="--birth-scale")o.birth_scale=real();
        else if(a=="--adaptive")o.adaptive=integer();
        else if(a=="--tile")o.tile=integer();
        else if(a=="--diversity")o.diversity=real();
        else if(a=="--writers")o.writers=integer();
        else if(a=="--mid-src")o.mid_src=integer();
        else if(a=="--fine-src")o.fine_src=integer();
        else if(a=="--consensus-step")o.consensus_step=integer();
        else if(a=="--early")o.early=real();
        else if(a=="--early-level")o.early_level=integer();
        else if(a=="--sheet-tile")o.sheet_tile=integer();
        else if(a=="--sheet-seeds")o.sheet_seeds=integer();
        else if(a=="--sheet-views")o.sheet_views=integer();
        else if(a=="--sheet-gap")o.sheet_gap=integer();
        else if(a=="--sheet-tol")o.sheet_tol=real();
        else if(a=="--sheet-weight")o.sheet_weight=real();
        else if(a=="--sheet-slope")o.sheet_slope=real();
        else if(a=="--sheet-smooth")o.sheet_smooth=real();
        else if(a=="--sheet-need")o.sheet_need=real();
        else if(a=="--sheet-rgb")o.sheet_rgb=real();
        else if(a=="--sheet-veto")o.sheet_veto=real();
        else if(a=="--sheet-hits")o.sheet_hits=real();
        else if(a=="--plane-fusion")o.plane_fusion=integer();
        else if(a=="--incidence")o.incidence=real();
        else if(a=="--min-cos")o.min_cos=real();
        else if(a=="--jpeg420")o.jpeg420=true;
        else if(a=="--merge-png")o.merge_png=true;
        else if(a=="--io-stats")o.io_stats=true;
        else if(a=="--async-gs")o.async_gs=true;
        else if(a=="--visibility")o.visibility=real();
        else if(a=="--vis-support")o.vis_support=real();
        else if(a=="--basis-views")o.basis_views=real();
        else if(a=="--basis-angle")o.basis_angle=real();
        else if(a=="--basis-min")o.basis_min=real();
        else if(a=="--basis-motion")o.basis_motion=real();
        else if(a=="--footprint-start")o.footprint_start=real();
        else if(a=="--footprint-gain")o.footprint_gain=real();
        else if(a=="--footprint-alpha")o.footprint_alpha=real();
        else if(a=="--footprint-cut")o.footprint_cut=real();
        else if(a=="--vis-band")o.vis_band=real();
        else if(a=="--vis-samples")o.vis_samples=integer();
        else if(a=="--patch-size")o.patch_size=real();
        else if(a=="--patch-fit")o.patch_fit=real();
        else if(a=="--patch-clean")o.patch_clean=real();
        else if(a=="--patch-spread")o.patch_spread=real();
        else if(a=="--patch-band")o.patch_band=real();
        else if(a=="--patch-color")o.patch_color=real();
        else if(a=="--aperture")o.aperture=real();
        else if(a=="--phase")o.phase=real();
        else if(a=="--tone")o.tone=real();
        else if(a=="--score-start")o.score_start=real();
        else if(a=="--peaks")o.peaks=real();
        else if(a=="--wide")o.wide=real();
        else if(a=="--narrow")o.narrow=real();
        else if(a=="--triangulate")o.triangulate=integer();
        else if(a=="--roundtrip")o.roundtrip=real();
        else if(a=="--plane-gain")o.plane_gain=real();
        else if(a=="--opposition")o.opposition=real();
        else if(a=="--support-power")o.support_power=real();
        else if(a=="--queue")o.queue=integer();
        else if(a=="--polish")o.polish=integer();
        else if(a=="--polish-views")o.polish_views=integer();
        else if(a=="--polish-radius")o.polish_radius=real();
        else if(a=="--polish-range")o.polish_range=real();
        else if(a=="--polish-tilt")o.polish_tilt=real();
        else if(a=="--polish-bias")o.polish_bias=real();
        else if(a=="--polish-geometry")o.polish_geometry=real();
        else if(a=="--polish-trust")o.polish_trust=real();
        else if(a=="--polish-prior")o.polish_prior=real();
        else if(a=="--polish-delta")o.polish_delta=real();
        else if(a=="--full-peers")o.micro_peers=false;
        else if(a=="--subpixel-batch")o.subpixel_batch=integer();
        else if(a=="--subpixel-passes")o.subpixel_passes=integer();
        else if(a=="--subpixel-src")o.subpixel_src=integer();
        else if(a=="--subpixel-window")o.subpixel_window=real();
        else if(a=="--subpixel-tol")o.subpixel_tol=real();
        else if(a=="--split-maps")o.split_maps=true;
        else if(a=="--transfer")o.transfer=integer();
        else if(a=="--transfer-min")o.transfer_min=integer();
        else if(a=="--transfer-max")o.transfer_max=integer();
        else if(a=="--transfer-window")o.transfer_window=real();
        else if(a=="--transfer-gain")o.transfer_gain=real();
        else if(a=="--transfer-tol")o.transfer_tol=real();
        else if(a=="--transfer-free")o.transfer_free=real();
        else if(a=="--transfer-trust")o.transfer_trust=real();
        else if(a=="--transfer-stop")o.transfer_stop=real();
        else if(a=="--transfer-stride")o.transfer_stride=integer();
        else if(a=="--track-threads")o.track_threads=integer();
        else if(a=="--raw-half")o.raw_half=true;
        else if(a=="--raw-full")o.raw_full=true;
        else if(a=="--focal-graph")o.focal_graph=real();
        else if(a=="--focus-units")o.focus_units=true;
        else if(a=="--resize-width")o.width=integer();
        else if(a=="--resize-height")o.height=integer();
        else if(a=="--jpeg-eighths")o.jpeg_eighths=integer();
        else if(a=="--paths")o.paths=real();
        else if(a=="--path-slope")o.path_slope=real();
        else if(a=="--path-break")o.path_break=real();
        else if(a=="--path-edge")o.path_edge=real();
        else if(a=="--path-jitter")o.path_jitter=real();
        else if(a=="--path-tilt")o.path_tilt=real();
        else if(a=="--path-bonus")o.path_bonus=real();
        else if(a=="--path-width")o.path_width=real();
        else if(a=="--axis-reserve")o.axis_reserve=integer();
        else if(a=="--axis-relax")o.axis_relax=real();
        else if(a=="--axis-onset")o.axis_onset=real();
        else if(a=="--axis-full")o.axis_full=real();
        else if(a=="--axis-density")o.axis_density=real();
        else if(a=="--ray-spread")o.ray_spread=real();
        else if(a=="--ray-power")o.ray_power=real();
        else if(a=="--ray-far")o.ray_far=real();
        else if(a=="--ray-gain")o.ray_gain=real();
        else if(a=="--ray-min")o.ray_min=real();
        else if(a=="--ray-max")o.ray_max=real();
        else if(a=="--ray-tol")o.ray_tol=real();
        else if(a=="--ray-window")o.ray_window=real();
        else if(a=="--hermite")o.hermite=real();
        else if(a=="--hermite-color")o.hermite_color=real();
        else if(a=="--hermite-curve")o.hermite_curve=real();
        else if(a=="--hermite-band")o.hermite_band=real();
        else if(a=="--hermite-veto")o.hermite_veto=real();
        else if(a=="--hermite-votes")o.hermite_votes=real();
        else if(a=="--hermite-sigma")o.hermite_sigma=real();
        else if(a=="--hermite-views")o.hermite_views=integer();
        else if(a=="--hermite-step")o.hermite_step=integer();
        else if(a=="--hermite-radius")o.hermite_radius=integer();
        else if(a=="--hermite-pairs")o.hermite_pairs=integer();
        else if(a=="--birth-ring")o.birth_ring=integer();
        else if(a=="--scout")o.scout=integer();
        else if(a=="--scout-passes")o.scout_passes=integer();
        else if(a=="--pair-measured")o.pair_measured=real();
        else if(a=="--pair-mutual")o.pair_mutual=real();
        else if(a=="--refine-views")o.refine_views=integer();
        else if(a=="--refine-at")o.refine_at=integer();
        else if(a=="--refine-quality")o.refine_quality=real();
        else if(a=="--camera-budget")o.camera_budget=integer();
        else if(a=="--view-fraction")o.view_fraction=real();
        else if(a=="--selection")o.selection=integer();
        else if(a=="--view-direction")o.view_direction=real();
        else if(a=="--bridge")o.bridge=integer();
        else if(a=="--bridge-step")o.bridge_step=integer();
        else if(a=="--bridge-span")o.bridge_span=integer();
        else if(a=="--bridge-rays")o.bridge_rays=integer();
        else if(a=="--bridge-color")o.bridge_color=real();
        else if(a=="--bridge-min")o.bridge_min=real();
        else if(a=="--bridge-band")o.bridge_band=real();
        else if(a=="--bridge-weight")o.bridge_weight=real();
        else if(a=="--bridge-views")o.bridge_views=real();
        else if(a=="--gpu-jpeg"){o.gpu_jpeg=integer();o.auto_jpeg=false;}
        else if(a=="--cpu-jpeg"){o.gpu_jpeg=0;o.auto_jpeg=false;}
        else if(a=="--jpeg-chunk")o.jpeg_chunk=integer();
        else if(a=="--audit-jpeg")o.audit_jpeg=true;
        else if(a=="--auto-jpeg")o.auto_jpeg=true;
        else if(a=="--mapped-output")o.mapped_output=true;
        else if(a=="--packet-kb")o.packet_kb=integer();
        else if(a=="--relay")o.relay=integer();
        else if(a=="--relay-tile")o.relay_tile=integer();
        else if(a=="--relay-step")o.relay_step=integer();
        else if(a=="--relay-span")o.relay_span=integer();
        else if(a=="--relay-mass")o.relay_mass=real();
        else if(a=="--relay-min")o.relay_min=real();
        else if(a=="--relay-views")o.relay_views=real();
        else if(a=="--relay-color")o.relay_color=real();
        else if(a=="--relay-weight")o.relay_weight=real();
        else if(a=="--relay-band")o.relay_band=real();
        else if(a=="--extend")o.extend=integer();
        else if(a=="--extend-min")o.extend_min=real();
        else if(a=="--extend-cos")o.extend_cos=real();
        else if(a=="--extend-error")o.extend_error=real();
        else if(a=="--extend-edge")o.extend_edge=real();
        else if(a=="--extend-alpha")o.extend_alpha=real();
        else if(a=="--lift")o.lift=integer();
        else if(a=="--lift-patch")o.lift_patch=integer();
        else if(a=="--stream-jpeg")o.stream_jpeg=true;
        else if(a=="--peers")o.peers=true;
        else if(a=="--gpu-png")o.gpu_png=integer();
        else if(a=="--png-share")o.png_share=real();
        else if(a=="--png-readers")o.png_readers=integer();
        else if(a=="--radiance")o.radiance=real();
        else if(a=="--angles")o.angles=real();
        else if(a=="--observations")o.observations=real();
        else if(a=="--noisefloor")o.noisefloor=real();
        else if(a=="--flyover")o.flyover=integer();
        else if(a=="--fly-step")o.fly_step=integer();
        else if(a=="--fly-fit")o.fly_fit=integer();
        else if(a=="--fly-disparity")o.fly_disparity=real();
        else if(a=="--fly-ratio")o.fly_ratio=real();
        else if(a=="--fly-gain")o.fly_gain=real();
        else if(a=="--fly-mass")o.fly_mass=real();
        else if(a=="--fly-views")o.fly_views=real();
        else if(a=="--fly-color")o.fly_color=real();
        else if(a=="--fly-search")o.fly_search=real();
        else if(a=="--fly-replace")o.fly_replace=real();
        else if(a=="--fly-radius")o.fly_radius=real();
        else if(a=="--fly-relax")o.fly_relax=real();
        else if(a=="--duo-jpeg")o.duo_jpeg=true;
        else if(a=="--jpeg-trial")o.jpeg_trial=integer();
        else if(a=="--backfill")o.backfill=real();
        else if(a=="--backfill-limit")o.backfill_limit=real();
        else if(a=="--backfill-gain")o.backfill_gain=real();
        else if(a=="--backfill-confidence")o.backfill_confidence=real();
        else if(a=="--backfill-visibility")o.backfill_visibility=real();
        else if(a=="--backfill-mass")o.backfill_mass=real();
        else if(a=="--backfill-sigma")o.backfill_sigma=real();
        else if(a=="--backfill-min")o.backfill_min=real();
        else if(a=="--backfill-arc")o.backfill_arc=integer();
        else if(a=="--auto-scale")o.auto_scale=true;
        else if(a=="--pitch-factor")o.pitch_factor=real();
        else if(a=="--cluster")o.cluster=real();
        else if(a=="--fan-keep")o.fan_keep=real();
        else if(a=="--quadric")o.quadric=real();
        else if(a=="--optical")o.optical=real();
        else if(a=="--isolate")o.isolate=real();
        else if(a=="--trim")o.trim=real();
        else if(a=="--recolor")o.recolor=real();
        else if(a=="--highpass")o.highpass=real();
        else if(a=="--density-power")o.density_power=real();
        else if(a=="--alpha-gain")o.alpha_gain=real();
        else if(a=="--length-unit")o.length_unit=real();
        else if(a=="--micro-peers")o.micro_peers=true;
        else if(a=="--shortlist")o.shortlist.picks=integer();
        else if(a=="--short-exchange")o.shortlist.exchange=integer();
        else if(a=="--short-disparity")o.shortlist.disparity=real();
        else if(a=="--short-tilt")o.shortlist.tilt=real();
        else if(a=="--short-trim")o.shortlist.trim=real();
        else if(a=="--short-band")o.shortlist.band=real();
        else if(a=="--short-home")o.shortlist.home=real();
        else if(a=="--short-foreign")o.shortlist.foreign=real();
        else if(a=="--short-chroma")o.shortlist.chroma=real();
        else if(a=="--fine-lift")o.fine_lift=integer();
        else if(a=="--fine-patch")o.fine_patch=integer();
        else if(a=="--frusta")o.frusta=integer();
        else if(a=="--wide-jpeg")o.wide_jpeg=true;
        else if(a=="--readahead")o.readahead=integer();
        else if(a=="--pair-vote")o.pair_vote=integer();
        else if(a=="--vote-budget")o.vote_budget=integer();
        else if(a=="--view-design")o.design.weight=real();
        else if(a=="--design-prior")o.design.prior=real();
        else if(a=="--design-agree")o.design.agree=real();
        else if(a=="--design-reuse")o.design.reuse=real();
        else if(a=="--design-rank")o.design.rank=real();
        else if(a=="--design-band")o.design.band=real();
        else if(a=="--design-target")o.design.target=real();
        else if(a=="--design-response")o.design.response=real();
        else if(a=="--design-floor")o.design.floor=integer();
        else if(a=="--fast-vote")o.fast_vote=integer();
        else if(a=="--bit-rank")o.bit_rank=true;
        else if(a=="--wide-refs")o.wide_refs=true;
        else if(a=="--fused-sums")o.fused_sums=integer();
        else if(a=="--stage-ply")o.stage_ply=integer();
        else if(a=="--rapid-components")o.fast_union=true;
        else if(a=="--prepare-output")o.prepare_output=integer();
        else if(a=="--front")o.front=real();
        else if(a=="--front-mode")o.front_mode=integer();
        else if(a=="--front-soft")o.front_soft=real();
        else if(a=="--front-band")o.front_band=real();
        else if(a=="--bend")o.bend=real();
        else if(a=="--bend-slope")o.bend_slope=real();
        else if(a=="--bend-mass")o.bend_mass=real();
        else if(a=="--bend-alpha")o.bend_alpha=real();
        else if(a=="--bend-veto")o.bend_veto=real();
        else if(a=="--bend-tension")o.bend_tension=real();
        else if(a=="--bend-stiff")o.bend_stiff=real();
        else if(a=="--bend-rgb")o.bend_rgb=real();
        else if(a=="--ellipse-cell")o.ellipse_cell=real();
        else if(a=="--ellipse-noise")o.ellipse_noise=real();
        else if(a=="--ellipse-cos")o.ellipse_cos=real();
        else if(a=="--ellipse-cmax")o.ellipse_cmax=real();
        else if(a=="--ellipse-mass")o.ellipse_mass=real();
        else if(a=="--ellipse-scale")o.ellipse_scale=real();
        else if(a=="--ellipse-ratio")o.ellipse_ratio=real();
        else if(a=="--ellipse-gain")o.ellipse_gain=real();
        else if(a=="--net")o.net=integer();
        else if(a=="--net-stage")o.net_stage=integer();
        else if(a=="--net-clean")o.net_clean=integer();
        else if(a=="--net-fit")o.net_fit=real();
        else if(a=="--net-prior")o.net_prior=real();
        else if(a=="--net-center")o.net_center=real();
        else if(a=="--arc-blend")o.arc_blend=real();
        else if(a=="--arc-width")o.arc_width=real();
        else if(a=="--arc-band")o.arc_band=real();
        else if(a=="--arc-depth")o.arc_depth=real();
        else if(a=="--arc-center")o.arc_center=real();
        else if(a=="--arc-pass")o.arc_pass=integer();
        else if(a=="--peak-fit")o.peak_fit=real();
        else if(a=="--peak-step")o.peak_step=real();
        else if(a=="--peak-radius")o.peak_radius=real();
        else if(a=="--peak-noise")o.peak_noise=real();
        else if(a=="--peak-dc")o.peak_dc=real();
        else if(a=="--peak-prior")o.peak_prior=real();
        else if(a=="--peak-angular")o.peak_angular=real();
        else if(a=="--peak-robust")o.peak_robust=real();
        else if(a=="--peak-min")o.peak_min=real();
        else if(a=="--peak-band")o.peak_band=real();
        else if(a=="--peak-levels")o.peak_levels=integer();
        else if(a=="--peak-smooth")o.peak_smooth=integer();
        else if(a=="--bend-flat")o.bend_flat=real();
        else if(a=="--bend-noise")o.bend_noise=real();
        else if(a=="--bend-visible")o.bend_visible=real();
        else if(a=="--bend-arc")o.bend_arc=real();
        else if(a=="--bend-clip")o.bend_clip=real();
        else if(a=="--bend-window")o.bend_window=real();
        else if(a=="--bend-lines")o.bend_lines=integer();
        else if(a=="--bend-radius")o.bend_radius=integer();
        else if(a=="--bend-levels")o.bend_levels=integer();
        else if(a=="--bend-iter")o.bend_iter=integer();
        else if(a=="--observe")o.observe=real();
        else if(a=="--obs-back")o.obs_back=real();
        else if(a=="--obs-free")o.obs_free=real();
        else if(a=="--obs-hit")o.obs_hit=real();
        else if(a=="--obs-rgb")o.obs_rgb=real();
        else if(a=="--obs-contrast")o.obs_contrast=real();
        else if(a=="--obs-noise")o.obs_noise=real();
        else if(a=="--shadow")o.shadow=real();
        else if(a=="--detail")o.detail=real();
        else if(a=="--detail-noise")o.detail_noise=real();
        else if(a=="--detail-range")o.detail_range=real();
        else if(a=="--detail-blur")o.detail_blur=real();
        else if(a=="--detail-min")o.detail_min=integer();
        else if(a=="--detail-max")o.detail_max=integer();
        else if(a=="--sensor-dim")o.sensor_dim=integer();
        else if(a=="--sensor-step")o.sensor_step=integer();
        else if(a=="--sensor-rounds")o.sensor_rounds=integer();
        else if(a=="--sensor-weight")o.sensor_weight=real();
        else if(a=="--rectify")o.rectify=real();
        else if(a=="--rectify-ncc")o.rectify_ncc=real();
        else if(a=="--rectify-contrast")o.rectify_contrast=real();
        else if(a=="--rectify-band")o.rectify_band=real();
        else if(a=="--rectify-prior")o.rectify_prior=real();
        else if(a=="--rectify-limit")o.rectify_limit=real();
        else if(a=="--rectify-samples")o.rectify_samples=integer();
        else if(a=="--rectify-step")o.rectify_step=integer();
        else if(a=="--rectify-sources")o.rectify_sources=integer();
        else if(a=="--photo-mp")o.photo_mp=integer();
        else if(a=="--photo-scale")o.photo_scale=real();
        else if(a=="--shift-x")o.shift_x=real();
        else if(a=="--shift-y")o.shift_y=real();
        else if(a=="--sample-pixels")o.sample_pixels=real();
        else if(a=="--sample-depth")o.sample_depth=real();
        else if(a=="--sample-views")o.sample_views=real();
        else if(a=="--sample-min")o.sample_min=real();
        else if(a=="--sample-max")o.sample_max=real();
        else if(a=="--sample-falloff")o.sample_falloff=real();
        else if(a=="--curve")o.curve=real();
        else if(a=="--curve-mass")o.curve_mass=real();
        else if(a=="--curve-cos")o.curve_cos=real();
        else if(a=="--curve-error")o.curve_error=real();
        else if(a=="--curve-alpha")o.curve_alpha=real();
        else if(a=="--curve-balance")o.curve_balance=real();
        else if(a=="--curvature")o.curvature=real();
        else if(a=="--curve-veto")o.curve_veto=real();
        else if(a=="--curve-side")o.curve_side=integer();
        else if(a=="--pool")o.pool=real();
        else if(a=="--pool-band")o.pool_band=real();
        else if(a=="--pool-cancel")o.pool_cancel=real();
        else if(a=="--pool-widen")o.pool_widen=real();
        else if(a=="--crossing")o.crossing=real();
        else if(a=="--cross-band")o.cross_band=real();
        else if(a=="--cross-blend")o.cross_blend=real();
        else if(a=="--cross-target")o.cross_target=real();
        else if(a=="--cross-prior")o.cross_prior=real();
        else if(a=="--cross-free")o.cross_free=real();
        else if(a=="--cross-trim")o.cross_trim=real();
        else if(a=="--cross-taps")o.cross_taps=integer();
        else if(a=="--cross-views")o.cross_views=integer();
        else if(a=="--auxiliary")o.auxiliary=integer();
        else if(a=="--aux-votes")o.aux_votes=integer();
        else if(a=="--aux-planes")o.aux_planes=integer();
        else if(a=="--aux-adapt")o.aux_adapt=integer();
        else if(a=="--aux-tile")o.aux_tile=integer();
        else if(a=="--aux-angle")o.aux_angle=real();
        else if(a=="--aux-tol")o.aux_tol=real();
        else if(a=="--aux-front")o.aux_front=real();
        else if(a=="--aux-window")o.aux_window=real();
        else if(a=="--aux-free")o.aux_free=real();
        else if(a=="--aux-hits")o.aux_hits=real();
        else if(a=="--aux-tone")o.aux_tone=real();
        else if(a=="--gap")o.gap=real();
        else if(a=="--gap-gain")o.gap_gain=real();
        else if(a=="--gap-keep")o.gap_keep=real();
        else if(a=="--gap-limit")o.gap_limit=real();
        else if(a=="--gap-align")o.gap_align=real();
        else if(a=="--gap-span")o.gap_span=real();
        else if(a=="--gap-seed")o.gap_seed=integer();
        else if(a=="--gap-birth")o.gap_birth=integer();
        else if(a=="--chart")o.chart=integer();
        else if(a=="--chart-width")o.chart_width=real();
        else if(a=="--chart-tau")o.chart_tau=real();
        else if(a=="--chart-floor")o.chart_floor=real();
        else if(a=="--chart-filter")o.chart_filter=real();
        else if(a=="--chart-offset")o.chart_offset=real();
        else if(a=="--chart-min")o.chart_min=real();
        else if(a=="--chart-sharp")o.chart_sharp=real();
        else if(a=="--chart-level")o.chart_level=real();
        else if(a=="--retune")o.retune=true;
        else if(a=="--guide-area")o.guide_area=real();
        else if(a=="--guide")o.guide=integer();
        else if(a=="--guide-solve")o.guide_solve=integer();
        else if(a=="--guide-warm")o.guide_warm=integer();
        else if(a=="--guide-rounds")o.guide_rounds=integer();
        else if(a=="--guide-angle")o.guide_angle=real();
        else if(a=="--guide-prior")o.guide_prior=real();
        else if(a=="--guide-pin")o.guide_pin=real();
        else if(a=="--guide-arc")o.guide_arc=real();
        else if(a=="--guide-range")o.guide_range=real();
        else if(a=="--guide-tangent")o.guide_tangent=real();
        else if(a=="--guide-rate")o.guide_rate=real();
        else if(a=="--tangent-passes")o.tangent_passes=integer();
        else if(a=="--tangent-sigma")o.tangent_sigma=real();
        else if(a=="--tangent-blend")o.tangent_blend=real();
        else if(a=="--derive-planes")o.derive_planes=integer();
        else if(a=="--slope-cutoff")o.slope_cutoff=real();
        else if(a=="--consolidate")o.consolidate=real();
        else if(a=="--merge-min")o.merge_min=real();
        else if(a=="--merge-alpha")o.merge_alpha=real();
        else if(a=="--merge-sigma")o.merge_sigma=real();
        else if(a=="--merge-soft")o.merge_soft=real();
        else if(a=="--merge-coherence")o.merge_coherence=real();
        else if(a=="--save-stereo")o.save_stereo=true;
        else if(a=="--span")o.span=integer();
        else if(a=="--span-pitch")o.span_pitch=real();
        else if(a=="--span-cos")o.span_cos=real();
        else if(a=="--span-error")o.span_error=real();
        else if(a=="--span-mass")o.span_mass=real();
        else if(a=="--span-alpha")o.span_alpha=real();
        else if(a=="--span-veto")o.span_veto=real();
        else if(a=="--span-size")o.span_size=real();
        else if(a=="--span-lines")o.span_lines=integer();
        else if(a=="--jpeg-parts")o.jpeg_parts=integer();
        else if(a=="--reader-pool")o.reader_pool=true;
        else if(a=="--inspect")o.inspect=true;
        else if(a=="--gray")o.color=false;
        else throw std::runtime_error("Unknown option "+a);
    }
    require(o.pair_vote>=0 && o.pair_vote<=3 && (!o.pair_vote || o.fast_vote) &&
            (!o.vote_budget || (o.fast_vote && o.vote_budget>=std::max(1,o.votes) && o.vote_budget<=o.ncheck)),
            "Pair and budget modes need a valid packed vector vote");
    require(o.design.weight>=0&&o.design.weight<=64&&(!o.design.weight||(o.vote_budget>0&&o.fast_vote&&
        o.pair_vote&&o.local&&o.adaptive&&o.scale==2&&o.parallax>.001f&&o.design.prior>.001f&&
        o.design.agree>=0.f&&o.design.agree<=1.f&&o.design.reuse>=0.f&&o.design.reuse<=2.f&&o.design.band>.01f&&
        o.design.rank>=0.f&&o.design.rank<2.f&&o.replay.empty())),"Invalid tile verification design");
    require(o.design.target>=0.f&&o.design.target<=1.f&&o.design.response>0.f&&o.design.response<=32.f&&
        o.design.floor>=1&&o.design.floor<=64&&(!o.design.target||(o.design.weight>0.f&&
        o.design.floor>=o.votes&&o.design.floor<=o.vote_budget)),"Invalid verification response budget");
    require(!o.fast_vote || (o.fast_vote>=1&&o.fast_vote<=4&&o.subpixel_batch&&o.micro_peers&&o.triangulate==3),
            "Vector votes require all fine peers and --triangulate 3");
    require(!o.bit_rank || (o.moments.enabled&&o.moments.views==1),"--bit-rank needs a single-view occupancy threshold");
    require(!o.wide_refs||o.moments.enabled,"--wide-refs needs oriented fusion");
    require(!o.fused_sums || (o.fused_sums>=1&&o.fused_sums<=4&&o.moments.enabled),
            "Warp reduction is available for moment fusion only");
    require(!o.stage_ply||(o.mapped_output&&o.moments.enabled&&o.stage_ply>0&&o.stage_ply<=4096),
            "Early PLY staging requires mapped output with direct moment fusion");
    require(!o.ray_graph||(!o.gravity&&!o.ground&&!o.complete&&!o.bridge&&!o.pose_only&&!o.auto_scale&&!o.focus_units&&!o.ray_spread&&
        !o.focal_graph&&o.planes>0&&o.graph_tracks>=0&&o.graph_depth>=0&&o.graph_depth<=1&&
        o.ray_expand>=0&&o.ray_expand<=5&&o.hint>0&&o.moments.enabled&&o.cal_iterations>0&&
        o.replay.empty()&&o.evidence.empty()&&o.from_gs.empty()&&!o.foreground),
        "A ray graph expects normalized lengths, a depth hint, sparse calibration and a plane sweep");
    require(o.refit>=0&&o.refit<=2&&(!o.refit||o.ray_graph),"Refit requires a ray graph");
    require(o.cal_unit>=0&&o.cal_unit<=100&&(!o.cal_unit||(o.cal_unit>.01f&&o.ray_graph&&o.cal_modes&&!o.cal_planes)),
            "Calibrated lengths require a ray graph and a pointwise coarse solver");
    require(!o.angular_prior||(o.cal_unit>0&&o.cal_flags==59&&o.cal_local==5&&!o.cal_chain&&!o.cal_rate&&!o.cal_mount),
        "Mean angular loss needs the common camera prior and normalized translations");
    require(o.cal_modes>=0&&o.cal_modes<=23&&(!o.cal_modes||o.cal_iterations>0),"Invalid camera coarse space");
    require(o.cal_frame>=0&&o.cal_frame<=2&&o.cal_clip>=0&&o.cal_center>=0&&o.cal_uncertainty>=0&&
        (!o.cal_frame||o.cal_iterations>0),"Invalid similarity frame correction");
    require(o.cal_support>=0&&o.cal_support<=1000&&(!o.cal_support||o.cal_iterations>0),"Invalid camera support");
    require(o.cal_couple>=0&&o.cal_couple<=1&&(!o.cal_couple||o.cal_iterations>0),"Invalid shared calibration preconditioner");
    require(o.cal_square>=0&&o.cal_square<=100000&&o.cal_rate>=0&&o.cal_chain>=0&&o.cal_mount>=0&&
            o.cal_rate<=10000&&o.cal_chain<=10000&&o.cal_mount<=10000&&
            (!(o.cal_square||o.cal_rate||o.cal_chain||o.cal_mount)||(o.cal_iterations>0&&o.cal_flags>3)),
            "Invalid camera sequence regularization");
    require(o.cal_exclude>=0&&o.cal_exclude<=1&&o.cal_delete>=0&&o.cal_delete<=1&&
            (!o.cal_delete||o.cal_exclude>0)&&(!o.cal_exclude||(o.cal_iterations&&o.cal_rounds>=2)),
            "Invalid camera exclusion or reweighting schedule");
    require(o.cal_rounds>0&&o.cal_rounds<=6&&o.cal_drift>0&&o.cal_residual>.01f&&
            o.cal_irls>=0&&o.cal_irls<=1&&o.cal_local>=0&&o.cal_local<8&&
            (!o.cal_local||(o.cal_iterations&&o.cal_flags>3)),"Invalid local calibration");
    const auto& kp=o.keypatch;
    require(!kp.passes || (o.cal_iterations&&kp.passes>0&&kp.passes<=7&&kp.neighbors>=1&&kp.neighbors<=5&&
          kp.radius>=1&&kp.radius<=5&&kp.step>.1f&&kp.limit>.01f&&kp.cut>=.2f&&kp.cut<.999f&&kp.noise>.05f&&
          kp.angle>0&&kp.angle<1&&kp.loss>.01f&&kp.gain>=0&&kp.gain<=2&&kp.boost>=0&&kp.boost<=6),
          "Patch refinement needs a calibrated sensor and valid patch parameters");
    require(!o.cal_planes||(o.cal_iterations&&o.cal_planes>0&&o.cal_planes<=256&&o.cal_split>=0&&o.cal_split<=10&&
              o.cal_thick>.01f&&o.cal_width>1&&o.cal_join>0&&o.cal_flat>=0&&o.cal_flat<=1.5f),
              "Plane ties need joint camera calibration and valid facet parameters");
    require(!o.cal_iterations || (o.cal_iterations>0&&o.cal_iterations<=250&&o.cal_flags>=0&&o.cal_flags<=127&&o.cal_speed>0&&o.cal_field>.00001f&&
            o.cal_budget>=1000&&o.cal_budget<=2000000&&o.cal_pose>0&&o.cal_lens>0&&o.cal_row>0&&o.cal_loss>0&&o.cal_pin>=1.e-6f&&
            o.cal_pin<=1.f&&o.film_weight!=0&&!o.shift_x&&!o.shift_y&&
            (o.pose_only||!kp.passes)),
            "Use unmodified intrinsics and --track-warp. Deferred patch calibration requires --pose-only");
    require(!o.film_weight || (o.moments.enabled && o.film_terms>0 && o.film_terms<=10 &&
              o.film_weight>=-2.f && o.film_weight<=3.f && o.film_limit>0 && o.film_limit<=4.f &&
              o.film_prior>.001f && o.replay.empty() && o.evidence.empty() && o.color &&
              (!o.compact||o.ray_graph) && o.view_fraction==1.f && !o.camera_budget && !o.sensor_weight && !o.rectify),
              "Stereo track correction requires unaltered color images and calibrated training tracks");
    require(!o.foreground || (o.raw_full && o.moments.enabled && o.evidence.empty() && o.replay.empty() &&
        !o.photo_mp && o.photo_scale==1 && !o.sub_png && !o.gpu_jpeg && !o.compact && !o.fast_png &&
        o.view_fraction==1 && !o.rectify && !o.refine_views && !o.auxiliary && o.color),
        "Alpha fusion needs original-resolution RGBA PNGs through --raw-full --standard-png");
    require(!(o.raw_half && o.raw_full),"Choose one image resolution");
    require(o.focal_graph>=0 && o.focal_graph<=1 && (!o.focal_graph||o.pose_only),
        "Focal source graph blend must be in [0,1] with pose-only mode");
    require(!o.sub_png || (o.raw_full && !o.photo_mp && o.photo_scale==1 && !o.gpu_jpeg && o.evidence.empty() && o.replay.empty()),
            "--sub-png requires full RGB and original dimensions");
    require(!o.preload || (o.preload>=1 && o.preload<=256 && o.overlap && o.color &&
        o.evidence.empty() && o.replay.empty() && o.from_gs.empty() && !o.gpu_png &&
        ((o.sub_png && !o.merge_png) || (o.gpu_jpeg && o.stream_jpeg))),
        "Preloading requires overlapping Sub PNG or GPU JPEG input");
    require(!o.audit_png||o.sub_png||(o.raw_full&&o.gpu_png),"--audit-png needs RGB PNG decoding");
    if(o.sub_png)o.fast_png=true;
    if(o.raw_half||o.raw_full){
        require(o.color && !o.width && (!o.fast_png||o.sub_png) && !o.jpeg420 &&
            !o.nvjpeg && (!o.gpu_png||o.raw_full) && !o.compact && !o.jpeg_eighths,"Raw RGB loading needs ordinary color inputs");
        o.stream=true;o.auto_jpeg=false;
    }
    require(!o.focus_units || (o.pose_only && o.from_gs.empty() && !o.auto_scale && !o.camera_budget),
        "Focus units need posed input and all cameras");
    require(o.nvjpeg>=0 && o.nvjpeg<=4096 && (!o.nvjpeg || (!o.compact&&!o.fast_png)),
        "--nvjpeg requires direct JPEG inputs and a maximum batch size of 1..4096");
    if(!o.color || o.nvjpeg || o.fast_png || o.compact || o.jpeg420 || o.queue!=1 ||
        !o.evidence.empty() || !o.replay.empty() || (o.jpeg_eighths && o.jpeg_eighths!=8))o.auto_jpeg=false;
    if(o.fast_png||o.overlap||o.nvjpeg||o.jpeg420||o.width||o.gpu_jpeg||o.auto_jpeg)o.stream=true;
    require(o.gpu_jpeg>=0 && o.gpu_jpeg<=1024 && (!o.audit_jpeg||o.gpu_jpeg) &&
        (o.jpeg_chunk==512||o.jpeg_chunk==1024||o.jpeg_chunk==2048||o.jpeg_chunk==4096) &&
        (!o.gpu_jpeg || (o.color && !o.nvjpeg && !o.fast_png && !o.compact && !o.jpeg420 && o.queue==1 &&
         o.evidence.empty() && o.replay.empty() && (o.jpeg_eighths==0 || o.jpeg_eighths==8))),
        "Use --gpu-jpeg BATCH with full-scale RGB JPEGs, without other decoder options");
    require(o.width>=0 && o.height>=0 && o.jpeg_eighths>=0 && o.jpeg_eighths<=8 &&
        ((!o.height && !o.jpeg_eighths) || o.width) &&
        (!o.width || (!o.jpeg420 && !o.fast_png && !o.merge_png && !o.nvjpeg)),
        "Native resizing needs --resize-width and a standard JPEG or PNG decoder");
    require(!o.jpeg420||(o.color&&!o.fast_png&&!o.nvjpeg),"--jpeg420 requires RGB JPEGs");
    require(o.gpu_png>=0 && o.gpu_png<=4096 && o.png_share>0 && o.png_share<=1 &&
        o.png_readers>=1 && o.png_readers<=128 && (!o.gpu_png || (o.raw_full&&!o.gpu_jpeg&&!o.foreground&&!o.merge_png)|| (o.merge_png&&o.fast_png)),
        "Use --gpu-png BATCH with --raw-full or --fast-png --merge-png, and --png-share (0,1]");
    require(!o.merge_png||(o.compact&&o.fast_png),"--merge-png requires --compact with --fast-png");
    if(o.compact){
        require(o.scale>=4,"--compact requires --scale 4 or 8");
        o.stream=true;
    }
    require(o.dense>=0&&o.dense<=3&&(!o.dense||(o.replay.empty()&&o.evidence.empty())),"--dense 1..3 requires photographs");
    require(o.retain==0||(o.retain>0 && (o.prior_level==4||o.prior_level==8) && o.prior_level>o.scale &&
        o.replay.empty()&&o.evidence.empty()&&!o.dense&&o.retain_tol>0&&o.retain_mode>=1&&o.retain_mode<=4),
        "Multiscale priors require coarser --prior-level and original photographs");
    if(o.pose_only && o.planes==0)o.planes=40;
    require(o.planes>=0 && o.planes<=1024 && o.hint>=0.f,"Invalid plane sweep options");
    require(!o.ground || (o.ground>=1&&o.ground<=3&&!o.dense&&o.evidence.empty()&&o.replay.empty()&&o.ground_threshold>0 &&
        o.ground_cos>.01f&&o.ground_weight>0.f),"Invalid --ground mode or input");
    require(!o.pavement || (o.ground && o.moments.enabled && !o.moments.cross_mass && o.pavement>0 && o.pavement<=8 &&
        o.pavement_views>0 && o.pavement_views<=32 && o.pavement_join>=0 && o.pavement_join<=2 && o.pavement_band>0 &&
        o.pavement_band<=2 && o.pavement_hit>0 && o.pavement_through>=0 && fabsf(o.pavement_shift)<1.25f &&
        o.pavement_clip>=1&&o.pavement_clip<=3),"Pavement needs measured ground and an oriented field");
    require(!o.ground_splat || (o.ground && o.ground_splat>0 && o.ground_splat<=32 && o.ground_sigma>0), "Invalid ground splat options");
    require(o.births>=0 && o.births<=32 && o.birth_mass>=0 && o.birth_scale>0 && o.birth_mode>=0 && o.birth_mode<=4 &&
        (!o.birth_mode||o.births>0),"Invalid direct disk options");
    require(o.tile>=16 && o.tile<=2048 && o.adaptive>=0 && o.adaptive<=7 && o.diversity>=0,"Invalid view selection options");
    if(!custom_step)o.gs_step=o.dense?1:o.subpixel_batch?o.scale/2:o.scale;
    require(o.gs=="off" && !o.export_gs && o.from_gs.empty() && o.evidence.empty() &&
            o.replay.empty() && !o.flyover && !o.derive_planes && !o.fit && !o.photo_fit,
            "This build accepts only direct reconstruction from original photographs");
    require((o.from_gs.empty()!=o.input.empty())&&!o.out.empty(),"Usage: twinscape --input <COLMAP root> --out <new run directory>");
    require(o.hold==0||o.hold>=2,"--hold 0 for all, or N>=2 for every Nth holdout");
    require(o.zmin>0 && o.zmax>o.zmin && o.voxel>0 && o.trunc>=o.voxel && o.min_weight>=0 && o.free_weight>=0 && o.falloff>=0, "Invalid fusion bounds");
    require(o.threads>0 && o.threads<=256 && o.nsrc>=1 && o.ncheck>=o.nsrc && o.ncheck<=64,"Invalid thread or view count");
    require(o.scale==2 || o.scale==4 || o.scale==8,"Depth stride must be 2, 4 or 8");
    require(o.coarse>=0 && o.mid>=0 && o.fine>=0 && o.tolerance>0 && o.votes>=0,"Invalid matching options");
    require(o.pitch>0 && o.sigma>0 && o.opacity>0 && o.opacity<1 && o.raster_batch>0 && o.fit>=0 && o.gs_step>0,"Invalid Gaussian options");
    validate_extra(o);
    return o;
}

