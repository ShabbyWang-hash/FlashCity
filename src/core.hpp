#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using std::string;
using std::vector;
inline void require(bool ok, const string &msg) {
    if (!ok) throw std::runtime_error(msg);
}
struct Timer {
    using Clock = std::chrono::steady_clock;
    Clock::time_point start = Clock::now();
    double elapsed() const { return std::chrono::duration<double>(Clock::now()-start).count(); }
};
struct DesignOptions {
    float weight=0,prior=.5f,agree=.72f,reuse=.82f,rank=.035f,band=1.25f;
    float target=0,response=1.f;
    int floor=4;
};
// All thresholds in this block scale with the reconstruction grid.
struct MomentOptions {
    int enabled=0, views=1, radius=2, passes=1;
    float spread=1.24f, band=.68f, reach=2.45f, smooth=.62f;
    float strength=.31f, coherence=.56f, rejection=.10f, balance=.42f;
    float minimum=0.f, weight=.65f, visible=0.f, guard=0.f;
    int mode=0, levels=0, rim=0, packed=0;
    float bright=.4f, sight=2.f, gate=5.4f, offset=.44f, veto=.45f, stitch=.55f, outlier=50.f;
    float facing=0, diversity=0, votes=0, clean=0, tighten=1, visibility_band=1;
    float shape=0, shape_spread=2.f, shape_band=.75f, shape_angle=.62f;
    int shape_radius=3, shape_passes=1, shape_mode=0;
    int refine=0;
    float anchor=.36f, curvature=.2f, plane_range=.8f;
    int affine=0;
    float affine_soft=.25f, affine_pin=6.f, affine_loss=.15f, affine_sor=1.23f;
    float affine_align=.55f, affine_min=.17f, affine_span=2.75f, affine_band=.98f, affine_mix=.36f;
    float axial=0,axial_loss=0,axial_weight=0,axial_anchor=0;
    float contour_parent=0,contour_tie=.63f;
    int order=0;
    float order_axis=.22f,order_floor=.46f,order_cos=.18f,order_pin=.057f,order_limit=.88f;
    int contour=0,contour_start=1;
    float contour_mixed=.38f,contour_penalty=.55f;
    float cross_mass=0,cross_floor=.07f,cross_alignment=.67f,cross_average=0.f;
    int jet=0,jet_jump=1;
    float jet_span=1.71f,jet_band=.68f,jet_exog=1.f,jet_flat=.18f,jet_ridge=.022f;
    float jet_views=3.6f,jet_tilt=.84f,jet_limit=.59f,jet_step=.88f,jet_side=.67f;
    int parallax_pairs=0;
    float pair_noise=1.55f,pair_scale=.65f,pair_shift=.9f,pair_release=0.f;
    int returns=0;
    float return_air=.045f,return_views=2.4f,return_span=.19f,return_mass=1.4f,return_face=.5f;
    float return_radius=2.35f,return_gain=2.45f,return_shift=.24f,return_release=.55f,return_cut=.0f;
    int vicinity=0;
    float vicinity_radius=1.55f,vicinity_band=.74f,vicinity_angle=.19f,vicinity_views=6.f;
    float vicinity_gain=1.f,vicinity_focus=.68f,vicinity_cut=.0f,vicinity_air=.04f,vicinity_move=.0f,vicinity_weight=5.f;
    int witness=0;
    float witness_views=3.5f,witness_angle=.235f,witness_weight=1.63f,witness_face=.61f;
    float witness_gain=2.4f,witness_air=.43f,witness_tilt=.46f,witness_anchor=.71f;
    float witness_regular=.24f,witness_scale=.32f;
    int probe=0;
    float probe_world=1.28f,probe_image=.76f,probe_peak=.58f,probe_occlusion=1.75f;
    int atlas=0,radial_fit=0;
    float radial_raw=1.f,radial_mass=.7f,radial_gain=.68f,radial_ridge=.028f,radial_clip=.48f,radial_contrast=1.f;
    float atlas_gain=.83f,atlas_width=1.65f,atlas_band=2.65f,atlas_range=3.18f;
    float atlas_conf=.38f,atlas_support=.48f,atlas_compress=.42f,atlas_align=.24f,atlas_clip=.71f;
    int contact=0;
    float contact_fit=1.f,contact_slope=.55f,contact_min=.28f,contact_plane=.16f,contact_clip=.52f;
    float contact_rate=.84f,contact_hold=.22f,contact_anchor=.64f,contact_conf=.26f,contact_band=.83f,contact_center=.63f;
    int modal=0;
    float primitive=0.f,primitive_core=.45f;
    float normal_chord=0.f,chord_decay=.08f,chord_flat=1.f;
    float chord_shape=0.f,normal_select=0.f;
    float normal_guard=0.f;
    float modal_space=1.9f,modal_depth=1.3f,modal_mass=.32f,modal_order=.5f;
    float modal_gain=1.f,modal_turn=.18f,modal_flat=.42f,modal_clip=.38f;
    int crease=0;
    float crease_turn=.14f,crease_noise=.13f,crease_gain=.69f,crease_skew=.82f,crease_clip=.32f,crease_bias=.06f;
    int layers=0;
    float layer_air=0.32f, layer_gain=1.28f, layer_scale=0.22f, layer_eye=0.3f, layer_views=1.86f, layer_span=0.21f, layer_back=0.2f, layer_arc=0.2f, layer_diffuse=0.07f, layer_shift=0.46f;
    int light_steps=0,light_groups=1,light_taps=5;
    float light_stride=.74f,light_dc=.18f,light_robust=15.f,light_noise=6.f;
    float light_gain=.72f,light_limit=.47f,light_veto=0,light_mass=.065f;
    int levelset=0;
    float level_mask=3.1f,level_band=2.55f,level_views=3.2f,level_face=.37f,level_angle=.11f;
    float level_color=35,level_gradient=.038f,level_free=.35f,level_scale=.23f,level_clip=.47f;
    float level_soft=.41f,level_mass=26.f;
    int sphere_levels=0,sphere_step=4,sphere_grow=0;
    float sphere_bend=.92f,sphere_limit=.65f,sphere_support=.032f,sphere_penalty=.64f;
    float sphere_mismatch=1.35f,sphere_lock=.22f,sphere_cos=.3f,sphere_mix=.08f;
    int flux=0,flux_grow=0,flux_filter=2;
    float flux_pin=.27f,flux_gain=.82f,flux_base=.55f,flux_soft=.38f,flux_width=1.85f;
    float flux_air=0,flux_inner=0,flux_band=3.25f,flux_support=.15f,flux_erode=.07f;
    float flux_leak=.03f,flux_retain=0,flux_sor=1.64f;
    int reproduce=0;
    float repro_min=2.2f,repro_sigma=.47f,repro_mix=.24f,repro_weak=.63f,repro_ridge=.11f;
    float repro_erode=0.f,repro_base=.75f,repro_limit=.52f,repro_retain=0;
    int harmonic=0, inner=3;
    float clip=1.85f, pin=4.f, share=.38f, leak=.07f, sor=1.14f, coverage=.29f;
    float preserve=0, erode=.001f, soft_pin=.24f;
    int panels=0,panel_mode=3,panel_gap=7,panel_budget=108000;
    int reach_steps=0,reach_trials=4096;
    float reach_decay=.996f,reach_occlude=.11f,reach_power=2.f;
    float chart_radius=0,chart_noise=4.f,chart_min=.26f,chart_repeat=.84f,chart_veto=2.5f;
    float chart_confirm=.44f,chart_exponent=1.f;
    int paint=0;
    float paint_rgb=14,paint_gradient=19,paint_angle=.185f,paint_affinity=29;
    float paint_decay=.96f,paint_care=.64f,paint_expand=.15f;
    float panel_outward=0.f;
    float panel_min=.0015f,panel_sigma=1.f,panel_extent=10.f,panel_cell=6.f;
    float panel_mass=3.f,panel_sight=1.5f,panel_guard=1.f,panel_relax=.2f;
    float panel_core=.32f,panel_blend=.82f,panel_limit=1.f,panel_depth=2.4f;
    int structure=0,form_steps=1;
    float form_height=1,form_precision=0,form_evidence=0;
    float form_noise=0,form_radius=2.f,form_protect=0;
    float form_arm=1.25f,form_span=1.3f,form_sigma=.95f,form_limit=.8f,form_gain=.75f;
    int pyramid=0;
    float recover=0, radius2=7.8f, span2=3.3f, band2=1.65f, mass2=4.f;
    float crossfade=.44f, reliable=.49f, cut2=.245f, carve=0;
    int extrapolate=0, transport=0;
    float apron=0, margin=1.12f, limit=.9f, bridge=.35f, soften=.17f, shrink=0, retain=.36f;
    float flow=.76f, flow_angle=.25f, flow_min=2.5f, flow_band=.7f;
    float scale=1.4f, cut=.2f, extend=1, cap=1;
    float photometry=0, photo_window=1.2f, photo_quality=.5f, photo_radius=.45f;
    int photos=0;
    float fill=1.f, bend=.12f, edge=.7f, weak=.08f;
};
struct InfoOptions {
    float bracket=0.f, anchor=.012f, adjust=1.f, certainty=0.f, robust=.19f, weight=0.f;
    int mode=0;
    float range=24.f, floor=.17f, flat=.48f, power=.32f;
};
struct PoolOptions {
    int picks=0,exchange=0;
    float disparity=.5f,tilt=1.2f,trim=.09f,band=.025f,home=1.08f,foreign=.96f,chroma=.0005f;
};
struct KeyPatchOptions {
    int passes=0,neighbors=3,radius=2;
    float step=1.3f,limit=1.6f,cut=.71f,noise=4.f,angle=.62f,loss=.92f,gain=.85f,boost=1.f;
};
struct Options {
    KeyPatchOptions keypatch;
    int cal_planes=0,cal_split=2;
    float cal_thick=1.15f,cal_width=52.f,cal_join=.18f,cal_flat=.8f;
    PoolOptions shortlist;
    InfoOptions info;
    MomentOptions moments;
    float film_weight=0,film_prior=2.f,film_limit=1.45f;
    int film_terms=6;
    int cal_local=0,cal_rounds=1;
    float cal_speed=1.f,cal_field=.12f,cal_residual=.45f,cal_drift=1.25f,cal_irls=.5f;
    float cal_exclude=0,cal_delete=0;
    bool hold_ties=false; // The CPU diagnostic harness sets this explicitly.
    int cal_modes=0,refit=0;
    float cal_unit=0;
    bool angular_prior=false;
    float cal_frame=0,cal_clip=1,cal_center=0,cal_uncertainty=.10f;
    float cal_support=0,cal_couple=0,cal_square=0,cal_chain=0,cal_rate=0,cal_mount=0;
    int cal_iterations=0,cal_flags=3,cal_budget=42000;
    float cal_pose=.4f,cal_lens=3.f,cal_row=7.f,cal_loss=1.f,cal_pin=.00012f;
    // Optional alpha supplied by the image file. Never passed to stereo.
    std::shared_ptr<vector<unsigned char>> foreground;
    fs::path input, out, evidence, from_gs;
    string images = "images_3.4175";
    int hold = 9, width = 0, height = 0, threads = 18;
    int nsrc = 6, ncheck = 12, scale = 2;
    float zmin = 0.08f, zmax = 2.0f, voxel = 0.01f, trunc = 0.04f;
    int min_weight = 1;
    float free_weight=1.f, falloff=0.f;
    int coarse = 6, mid = 2, fine = 1, votes = 1;
    float tolerance = 0.010f, photo = 0.25f, refine = 1.0f;
    bool dump_depth = false;
    fs::path replay;
    float pitch=.008f, sigma=.72f, opacity=.92f, splat_trunc=.018f;
    int fit=0, raster_batch=24, gs_step=2;
    string gs="off";
    bool export_gs=false,z_distance=false;
    int complete=0, smooth=0, gravity=0;
    float fill_weight=.25f;
    float window=1.f;
    float contrast=1.f;
    bool stream=false;
    int consensus=0;
    float geo_gain=.55f;
    int min_component=0;
    int relax=0;
    float gs_weight=.55f;
    bool compact=false;
    int corners=0;
    float support=0.f;
    float tail=1.f;
    float field_gain=.25f;
    float field_min=1.f;
    int seed_weight=-1;
    int dense=0;
    int local=0;
    float parallax=.15f;
    int preload=0;
    bool fast_png=false,sub_png=false,audit_png=false;
    bool overlap=false;
    int footprint=0;
    int photo_fit=0;
    float photo_reg=10.f;
    float photo_radius=.55f;
    float photo_tilt=1.f;
    bool center_patch=false;
    float confidence=0.f;
    float adapt=0.f;
    float field_alpha=0.f;
    float coherence=0.f;
    float retain=0.f;
    int prior_level=4;
    int retain_votes=2;
    float retain_tol=1.5f;
    int retain_mode=1;
    int nvjpeg=0;
    bool pose_only=false,map_tracks=false,ray_graph=false;
    float graph_tracks=16,graph_depth=.5f,ray_expand=1.6f;
    int planes=0;
    float hint=0.f;
    int ground=0;
    int pavement=0,pavement_views=1,pavement_join=1;
    float pavement_band=.31f,pavement_hit=.08f,pavement_through=.85f,pavement_shift=0.f,pavement_clip=1.43f;
    float ground_threshold=.15f;
    float ground_weight=1.f;
    float ground_cos=.16f;
    int ground_splat=0;
    float ground_sigma=1.1f;
    int births=0;
    int birth_mode=0;
    float birth_mass=0.f;
    float birth_scale=1.f;
    int adaptive=0;
    int tile=128;
    float diversity=1.f;
    int writers=0;
    int mid_src=0;
    int fine_src=0;
    int consensus_step=2;
    float early=0.f;
    int early_level=4;
    int sheet_tile=0,sheet_seeds=7,sheet_views=10,sheet_gap=2;
    float sheet_tol=.003f,sheet_weight=1.23f,sheet_slope=2.5f,sheet_smooth=0.f;
    float sheet_need=1.12f,sheet_rgb=27.f,sheet_veto=1.f,sheet_hits=1.6f;
    int plane_fusion=0;
    float incidence=0.f;
    float min_cos=.35f;
    bool jpeg420=false;
    bool merge_png=false;
    bool io_stats=false;
    bool async_gs=false;
    float visibility=0.f;
    float vis_support=0.f;
    float basis_views=0.f,basis_angle=0.f,basis_min=.18f,basis_motion=0.f;
    float footprint_start=.82f,footprint_gain=0.f,footprint_alpha=0.f,footprint_cut=0.f;
    float vis_band=1.5f;
    int vis_samples=5;
    float patch_size=2.6f;
    float patch_fit=0.f;
    float patch_clean=0.f;
    float patch_spread=0.f;
    float patch_band=.68f;
    float patch_color=0.f;
    float aperture=0.f;
    float phase=0.f;
    float tone=0.f;
    float score_start=.3f;
    float peaks=1.f;
    float wide=0.f;
    float narrow=0.f;
    int triangulate=0;
    float roundtrip=0.f;
    float plane_gain=1.f;
    float opposition=0.f;
    float support_power=0.f;
    int queue=1;
    int polish=0,polish_views=0;
    float polish_radius=1.03f,polish_range=32.f,polish_tilt=1.f,polish_bias=.80f;
    float polish_geometry=.008f,polish_trust=0.f,polish_prior=.55f,polish_delta=.56f;
    int subpixel_batch=0;
    int subpixel_passes=1;
    int subpixel_src=0;
    float subpixel_window=0.f;
    float subpixel_tol=1.f;
    bool split_maps=false;
    int transfer=0;
    int transfer_min=2;
    int transfer_max=2;
    float transfer_window=0.f;
    float transfer_gain=.55f;
    float transfer_tol=.85f;
    float transfer_free=.25f;
    float transfer_trust=0.f;
    float transfer_stop=0.f;
    int transfer_stride=3;
    int track_threads=0;
    int jpeg_eighths=0;
    int camera_budget=0;
    float paths=0.f,path_slope=.2f,path_break=1.16f,path_edge=.045f;
    float path_jitter=.35f,path_tilt=.2f,path_bonus=.63f,path_width=1.25f;
    float ray_spread=0.f,ray_power=1.f,ray_far=.46f,ray_gain=1.f;
    float ray_min=.90f,ray_max=2.35f,ray_tol=0.f,ray_window=0.f;
    int birth_ring=0;
    float hermite=0.f,hermite_color=42.f,hermite_curve=.71f,hermite_band=2.f;
    float hermite_veto=1.35f,hermite_votes=1.f,hermite_sigma=1.18f;
    int hermite_views=48,hermite_step=4,hermite_radius=28,hermite_pairs=2;
    int scout=0,scout_passes=3;
    float pair_measured=0.f,pair_mutual=.36f;
    int refine_views=0,refine_at=8;
    int axis_reserve=0;
    float axis_relax=0.f,axis_onset=.40f,axis_full=.74f,axis_density=0.f;
    float refine_quality=0.f;
    float view_fraction=1.f;
    int selection=3;
    float view_direction=.55f;
    int bridge=0;
    int bridge_step=8;
    int bridge_span=384;
    int bridge_rays=3;
    float bridge_color=20.f;
    float bridge_min=1.f;
    float bridge_band=2.2f;
    float bridge_weight=.65f;
    float bridge_views=2.f;
    int gpu_jpeg=0;
    int jpeg_chunk=2048;
    bool audit_jpeg=false;
    bool auto_jpeg=false;
    bool mapped_output=false;
    int packet_kb=0;
    int relay=0;
    int relay_tile=32;
    int relay_step=6;
    int relay_span=2;
    float relay_mass=1.f;
    float relay_min=.12f;
    float relay_views=1.8f;
    float relay_color=25.f;
    float relay_weight=1.f;
    float relay_band=1.4f;
    int extend=0;
    float extend_min=3.f;
    float extend_cos=.72f;
    float extend_error=1.05f;
    float extend_edge=2.2f;
    float extend_alpha=1.f;
    int lift=0;
    int lift_patch=13;
    bool stream_jpeg=false;
    bool peers=false;
    int gpu_png=0;
    float png_share=1.f;
    int png_readers=8;
    float radiance=0.f;
    float angles=0.f;
    float observations=0.f;
    float noisefloor=7.f;
    int flyover=0;
    int fly_step=2;
    int fly_fit=1;
    float fly_disparity=.1f;
    float fly_ratio=1.5f;
    float fly_gain=.65f;
    float fly_mass=.45f;
    float fly_views=1.2f;
    float fly_color=28.f;
    float fly_search=.7f;
    float fly_replace=0.f;
    float fly_radius=1.75f;
    float fly_relax=.4f;
    bool duo_jpeg=false;
    int jpeg_trial=0;
    float backfill=0.f;
    float backfill_limit=.85f;
    float backfill_gain=1.f;
    float backfill_confidence=1.5f;
    float backfill_visibility=3.f;
    float backfill_mass=.55f;
    float backfill_sigma=.9f;
    float backfill_min=.18f;
    int backfill_arc=0;
    bool auto_scale=false;
    float pitch_factor=1.f;
    float cluster=0.f,fan_keep=-1.f;
    float quadric=.025f;
    float optical=0.f;
    float isolate=0.f;
    float trim=0.f;
    float recolor=0.f;
    float highpass=0.f;
    float density_power=1.f;
    float alpha_gain=1.f;
    float length_unit=1.f;
    bool micro_peers=false;
    int fine_lift=0;
    int fine_patch=13;
    int frusta=0;
    bool wide_jpeg=false;
    int readahead=0;
    int prepare_output=0;
    int pair_vote=0,vote_budget=0;
    DesignOptions design;
    int fast_vote=0, fused_sums=0;
    bool bit_rank=false,wide_refs=false;
    int stage_ply=0;
    bool fast_union=false;
    float front=0.f,front_soft=.8f,front_band=1.75f;
    int front_mode=1;
    float gap=0.f,gap_gain=.75f,gap_keep=.14f,gap_limit=1.65f,gap_align=.78f,gap_span=1.20f;
    float bend=0.f,bend_slope=.31f,bend_mass=.14f,bend_alpha=.56f,bend_veto=1.f;
    float bend_tension=.085f,bend_stiff=98.f,bend_rgb=36.f;
    float arc_blend=0.f,arc_width=1.f,arc_band=0.f,arc_depth=1.f,arc_center=0.f;
    int arc_pass=0;
    int net=0,net_stage=0,net_clean=1;
    float net_fit=0.f,net_prior=.085f,net_center=.13f;
    bool arc()const{return arc_blend!=0 || arc_width!=1 || arc_band!=0 || arc_depth!=1 || arc_center!=0;}
    void clear_arc(){arc_blend=arc_band=arc_center=0;arc_width=arc_depth=1;arc_pass=0;}
    float peak_fit=0.f,peak_step=.61f,peak_radius=1.55f,peak_noise=4.f,peak_dc=.4f;
    float peak_prior=.016f,peak_angular=.28f,peak_robust=28.f,peak_min=1.32f,peak_band=1.82f;
    int peak_levels=1,peak_smooth=2;
    float bend_flat=0.f,bend_noise=5.f,bend_visible=0.f,bend_arc=0.f,bend_clip=0.f,bend_window=4.f;
    int bend_lines=2,bend_radius=10,bend_levels=4,bend_iter=24;
    float observe=0.f,obs_back=0.f,obs_free=0.f,obs_hit=0.f,obs_rgb=0.f,obs_contrast=0.f,obs_noise=4.f;
    float curve=0.f,curve_mass=.012f,curve_cos=.56f,curve_error=1.f,curve_alpha=.66f;
    float curve_balance=.48f,curvature=1.f,curve_veto=.7f;
    int curve_side=4;
    float pool=0.f,pool_band=.72f,pool_cancel=.70f,pool_widen=.25f;
    float crossing=0.f,cross_band=1.9f,cross_blend=.5f,cross_target=.76f,cross_prior=.14f;
    float cross_free=.55f,cross_trim=.025f;
    int cross_taps=5,cross_views=36;
    int auxiliary=0,aux_votes=1,aux_planes=86,aux_adapt=0,aux_tile=80;
    float aux_angle=.144f,aux_tol=.006f,aux_front=.16f,aux_window=.70f,aux_free=.62f,aux_hits=.12f,aux_tone=0.f;
    int gap_seed=1,gap_birth=3;
    int chart=0;
    float chart_width=.76f,chart_tau=1.72f,chart_floor=.18f,chart_filter=0.f;
    float chart_min=.03f,chart_sharp=.30f,chart_offset=.44f,chart_level=.36f;
    bool retune=false;
    float guide_area=.10f;
    int guide=0,guide_solve=12,guide_warm=1,guide_rounds=1;
    float guide_angle=.52f,guide_prior=.02f,guide_pin=.014f,guide_arc=.95f;
    float guide_range=2.5f,guide_tangent=.09f,guide_rate=.67f;
    int tangent_passes=0;
    float tangent_sigma=.65f;
    float tangent_blend=.85f;
    int derive_planes=0;
    float slope_cutoff=1.f;
    float consolidate=0.f;
    // Compact covariance model of a locally coherent sheet
    bool elliptic=false;
    float ellipse_cell=0.f,ellipse_noise=.28f,ellipse_cos=.87f,ellipse_cmax=65.f;
    float ellipse_mass=1.f,ellipse_scale=1.f,ellipse_ratio=4.f,ellipse_gain=.98f;
    float merge_min=.48f;
    float merge_alpha=.9f;
    float merge_sigma=.76f;
    float merge_soft=.8f;
    float merge_coherence=0.f;
    bool save_stereo=false;
    int span=0;
    float span_pitch=5.f;
    float span_cos=.76f;
    float span_error=.6f;
    float span_mass=3.f;
    float span_alpha=.78f;
    float span_veto=2.5f;
    float span_size=.5f;
    int span_lines=1;
    int jpeg_parts=1;
    bool reader_pool=false;
    float shadow=0.f,detail=0.f,detail_noise=2.9f,detail_range=29.f,detail_blur=.0f;
    int detail_min=1,detail_max=8;
    float rectify=0.f,rectify_ncc=.86f,rectify_contrast=3.8f,rectify_band=.24f,rectify_prior=2.f,rectify_limit=1.35f;
    int sensor_dim=6,sensor_step=4,sensor_rounds=7;
    float sensor_weight=0.f;
    int rectify_samples=4096,rectify_step=4,rectify_sources=21;
    int photo_mp=0;
    float photo_scale=1.f,shift_x=0.f,shift_y=0.f;
    float sample_pixels=-1.f,sample_depth=.50f,sample_views=.50f;
    float sample_min=.79f,sample_max=2.80f,sample_falloff=1.f;
    bool raw_half=false,raw_full=false,focus_units=false;
    float focal_graph=0.f;
    bool inspect = false, color = true;
};
#ifdef __CUDACC__
#define HD __forceinline__ __host__ __device__
#else
#define HD inline
#endif
struct V {
    float x,y,z;
    HD V operator+(V b) const {return {x+b.x,y+b.y,z+b.z};}
    HD V operator-(V b) const {return {x-b.x,y-b.y,z-b.z};}
    HD V operator*(float s) const {return {x*s,y*s,z*s};}
    HD float dot(V b) const {return x*b.x+y*b.y+z*b.z;}
    HD V cross(V b) const {return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    HD float norm2() const {return dot(*this);}
    HD float norm() const {return sqrtf(norm2());}
    HD V unit() const {return (*this)*(1.0f/fmaxf(norm(),1e-20f));}
};
// Pixel coordinates are measured from the upper left corner, with texel centers at i+1/2.
struct Camera {
    V rx, ry, rz, t, center;
    float fx, fy, cx, cy;
    HD V rotate(V p) const {return {rx.dot(p), ry.dot(p), rz.dot(p)};}
    HD V unrotate(V p) const {return rx*p.x+ry*p.y+rz*p.z;}
    HD V camera(V p) const {return rotate(p)+t;}
    HD V ray(float u, float v) const {return rz+rx*((u-cx)/fx)+ry*((v-cy)/fy);}
    HD V world(float u, float v, float z) const {return center+ray(u,v)*z;}
    HD V project(V p) const {
        V q=camera(p); float r=1.0f/q.z;
        return {fx*q.x*r+cx,fy*q.y*r+cy,q.z};
    }
};
struct Seed { float u,v,z,quality; };
struct Film {float x[10],y[10];};
struct Scene {
    std::function<void(Scene&,const Options&,const unsigned char*)> patch_solve;
    vector<Film> films;
    size_t film_count=0;
    double film_time=0;
    int w=0,h=0,held=0,skipped=0;
    int original_w=0,original_h=0,decode_w=0,decode_h=0,eighths=8;
    V up{};
    float radius=0,dispersion=0;
    vector<Camera> cams,prior_cams;
    vector<string> names;
    // Populated only in the short-lived image task. No state from an
    // earlier reconstruction process is ever read or retained.
    std::unique_ptr<unsigned char[]> filtered_png;
    vector<vector<unsigned char>> jpeg_files;
    std::unique_ptr<Seed[]> seeds;
    vector<int> offsets;
    vector<int> sources;
    vector<float> median;
    int n() const {return int(cams.size());}
};
Scene load_scene(Options& opt,const std::function<void(const Scene&)>& on_views={});
void print_scene(const Scene& scene, const Options& opt);
void decode(const Scene&, const Options&, unsigned char* pixels, int channels);
void preload_photos(Scene&,const Options&);
int stream_images(const Scene&,const Options&,unsigned char* device,int channels);
