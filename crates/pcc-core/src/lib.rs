pub mod align;
mod align_icp;
mod align_pairs;
pub mod alignment;
pub mod ascii_io;
pub mod ascii_parse;
pub mod asprs_grid;
pub mod audit;
pub mod bcf_export;
pub mod bev;
pub mod bev_features;
pub mod bug_redact;
pub mod bug_report;
pub mod camera_mp4;
pub mod camera_path;
pub mod clearance;
mod clearance_io;
pub mod cloud;
pub mod control;
pub mod copc;
pub mod copc_stream;
pub mod copilot;
mod corridor_io;
pub mod diff;
mod diff_io;
pub mod dxf;
pub mod e57_io;
pub mod edit;
pub mod export;
pub mod fence;
pub mod gcp;
mod gcp_export;
pub mod geotiff;
pub mod ground_classify;
pub mod ids_audit;
pub mod ids_xml;
mod ifc_entities;
pub mod ifc_export;
pub mod ifc_fix;
pub mod ifc_step;
pub mod ifc_step_read;
pub mod inventory;
pub mod landxml_read;
pub mod license;
pub mod measure;
pub mod mesh;
pub mod mesh_diff;
pub mod mesh_io;
mod mesh_io_ifc;
pub mod model_update_status;
pub mod multi_cloud;
pub mod native_extract;
pub mod native_vectorize;
pub mod nilabs;
pub mod nilabs_adapt;
pub mod nilabs_batch;
pub mod nilabs_extract;
pub mod nilm;
pub mod qa;
pub mod raster;
pub mod scalar_field;
pub mod scalar_io;
mod scalar_las_vlr;
mod scalar_merge;
mod scalar_text_io;
pub mod scene;
pub mod scene_merge_io;
pub mod section;
pub mod segment;
pub mod sensor_profile;
pub mod sim_export;
pub mod sim_nav2;
pub mod sor;
pub mod spatial_index;
pub mod subsample;
mod subsample_io;
pub mod surface;
pub mod surface_io;
pub mod template_step;
pub mod topo_head;
pub mod tzf;
pub mod undo_budget;
pub mod units;
pub mod update_check;
pub mod volume;
mod volume_io;
pub mod x9;

pub use align::{
    align_cloud_helmert, align_icp_point_to_plane, apply_rigid_transform_to_cloud,
    apply_vertical_bias_to_cloud, parse_correspondences_csv, parse_correspondences_csv_str,
    parse_correspondences_csv_with_min, solve_helmert_3d, AlignmentReport, ControlCorrespondence,
    ControlPointResidual, IcpParams, RegistrationProvenance, RigidTransform3d,
};
pub use align_pairs::{
    align_cloud_helmert_with_options, load_correspondences_csv_pairs, preview_helmert_pairs,
    rigid_transform_to_matrix4x4, solve_helmert_3d_with_options, write_correspondences_csv,
    write_transform_matrix4x4, HelmertOptions, HelmertPreview,
};
pub use alignment::{
    format_station, format_station_offset, parse_landxml_alignment, parse_landxml_alignment_str,
    AlignmentFrame, CorridorAlignment, StationOffset,
};
pub use ascii_io::{
    load_ascii_path, load_ascii_path_with_mapping, load_last_ascii_mapping, peek_ascii_cloud,
    peek_ascii_cloud_with_delimiter, save_last_ascii_mapping, stream_from_ascii_path,
    stream_from_ascii_path_with_mapping,
};
pub use ascii_parse::{
    is_ascii_cloud_path, AsciiColumnRole, AsciiDelimiter, AsciiMapping, AsciiPeek,
};
pub use asprs_grid::{apply_asprs_grid_to_cloud, AsprsGrid};
pub use audit::{audit_scan, ScanAudit};
pub use bcf_export::{
    bcf_topics_from_mesh_diff, bcf_topics_from_qa_queue, deterministic_uuid, export_bcfzip,
    BcfCameraPose, BcfExportSummary, BcfTopicInput, BcfVersion,
};
pub use bev::{
    build_bev_scene, build_bev_scene_from_cloud, build_bev_scene_from_las_path,
    build_bev_scene_from_las_path_scaled, build_channels, build_channels_with_intensity_mask,
    build_tiles, meters_per_linear_unit, scale_intensity, BevColumns, BevPoint, BevScene, BevTile,
    TileEntry, FEATURE_SPEC_HASH,
};
pub use bug_report::{
    build_github_issue_url, build_redacted_bug_report, collect_environment,
    compute_bug_fingerprint, default_bug_report_dir, extract_cloud_metadata_from_path,
    format_utc_timestamp, generate_bug_id, hash_receipt_file, redact_sensitive_text,
    submit_bug_report, validate_bug_report_url, write_bug_report_file, BugCloudMetadata,
    BugComponent, BugEnvironment, BugRedactionSummary, BugReportInput, BugReportPayload,
    BugSeverity, BugSource, BugSubmissionReceipt, BUG_REPORT_SCHEMA_V1, DEFAULT_BUG_REPORT_URL,
    ENV_BUG_REPORT_URL, GITHUB_NEW_ISSUE_URL,
};
pub use camera_mp4::{
    resolve_ffmpeg_bin, validate_flythrough_video_params, validate_mp4_export_path, Mp4FrameWriter,
    DEFAULT_FLYTHROUGH_CRF, DEFAULT_FLYTHROUGH_FPS, DEFAULT_FLYTHROUGH_HEIGHT,
    DEFAULT_FLYTHROUGH_WIDTH, ENV_FFMPEG_BIN,
};
pub use camera_path::{
    apply_leg_durations, keyframes_from_viewpoints, parse_camera_schedule_text, parse_vec3_f64,
    sample_camera_path, sample_flythrough_frame_times, validate_camera_pose, validate_viewpoint,
    CameraInterpolation, CameraPathKeyframe, CameraViewpoint, DEFAULT_VIEWPOINT_DURATION_S,
    MAX_VIEWPOINTS,
};
pub use clearance::{
    analyze_clearance, clearance_to_qa_flags, ClearanceFinding, ClearanceMode, ClearanceParams,
    ClearanceReport,
};
pub use clearance_io::{write_clearance_csv, write_clearance_dxf};
pub use cloud::{
    next_cloud_id, CloudBounds, CloudPointGpu, CloudSummary, CrsInfo, LoadStreamEvent, PointCloud,
};
pub use control::{
    control_port_from_env, create_and_write_control_token, normalize_control_method,
    parse_control_line, parse_ctl_params, send_control_request, send_control_request_with_token,
    validate_screenshot_path, write_control_token_to_path, DEFAULT_CONTROL_PORT,
    MAX_CONTROL_LINE_BYTES, MAX_CONTROL_RESPONSE_BYTES,
};
pub use copc::{
    copc_node_bounds, parse_copc_info_vlr, read_copc_octree, select_visible_copc_nodes, CopcInfo,
    CopcNode,
};
pub use copc_stream::{
    copc_vram_budget_from_env, CopcLruStreamer, CopcStreamSource, MaterializedRegion,
    DEFAULT_COPC_VRAM_BUDGET_BYTES,
};
pub use copilot::{
    fallback_parse_intent, parse_copilot_plan, run_copilot_query, CameraViewArg, ColorModeArg,
    CopilotBackend, CopilotConfig, CopilotContext, CopilotPlan, PccAction, PROFILE_DEPTH_MAX,
    PROFILE_DEPTH_MIN,
};
pub use corridor_io::{write_cross_sections_dxf, write_station_offset_csv};
pub use diff::{
    attach_diff_scalar_field, compute_cloud_diff, compute_cloud_to_surface_diff,
    diverging_delta_rgba, DiffHistogram, DiffMode, DiffParams, DiffResult, DiffSummary,
    DIFF_HISTOGRAM_BINS,
};
pub use diff_io::{write_diff_report_csv, write_diff_report_json};
pub use dxf::{
    feature_id_for_point, feature_id_for_polyline, validate_layer_name, DxfDocument, DxfPoint3d,
    DxfPolyline3d, FeatureOrigin, FeatureReviewStatus, LayerPunchcardSummary,
    CLOSED_POLYGON_MIN_VERTS_ERR, DXF_ACADVER, DXF_FORMAT_LABEL,
};
pub use e57_io::{load_e57_path, stream_from_e57_path, E57_DEFAULT_CRS_LABEL};
pub use edit::{
    delete_polyline_vertex, find_nearest_same_layer_polyline, join_polylines, move_point,
    move_polyline_vertex, move_qa_flag, move_qa_polyline_vertex, reassign_polyline_layer,
    reclassify_point, reclassify_qa_flag, split_polyline_at_vertex,
};
pub use export::{
    export_cloud_las_laz, export_geojson, export_scope_for_cloud, export_survey_csv,
    receipt_path_for_export, validate_export_path, write_export_receipt,
    write_export_receipt_with_meta, CsvCoordOrder, ExportReceiptMeta, SurveyExportFormat,
    DEFAULT_INCLUDE_POLYLINE_VERTICES,
};
pub use fence::{
    apply_world_xy_fence, apply_world_xy_fence_in_place, capture_fence_class_snapshot,
    count_world_xy_fence_affected, point_in_polygon_2d, restore_fence_deltas,
    swap_fence_class_snapshot, swap_fence_deltas, FenceAction, FenceDelta, FenceEditResult,
    ERR_FENCE_EMPTY_UNDO, ERR_FENCE_INVALID_ACTION, ERR_FENCE_INVALID_CLASS, ERR_FENCE_LOADING,
    ERR_FENCE_MISSING_POLYGON, ERR_FENCE_MISSING_TARGET_CLASS, ERR_FENCE_NON_FINITE,
    ERR_FENCE_TOO_FEW_VERTICES, ERR_FENCE_TOO_MANY_POINTS, ERR_FENCE_UNDO_BUDGET_EXCEEDED,
    ERR_TOO_MANY_FENCE_VERTICES, FENCE_NOISE_CLASS, MAX_FENCE_VERTICES,
};
pub use gcp::{
    evaluate_gcps, evaluate_gcps_with_tolerance, parse_gcp_csv, parse_gcp_csv_str,
    validate_gcp_input_path, validate_gcp_output_path, validate_gcp_params, write_gcp_report_csv,
    write_gcp_report_json, GcpCoordOrder, GcpPoint, GcpReport, GcpResidual, GcpSummary,
    DEFAULT_GCP_SEARCH_RADIUS, DEFAULT_GCP_TOLERANCE, GCP_ERR_CONTROL_CHARS, GCP_ERR_CSV_EXT,
    GCP_ERR_EMPTY_FILE, GCP_ERR_EMPTY_PATH, GCP_ERR_EMPTY_REPORT, GCP_ERR_INPUT_EXT,
    GCP_ERR_INVALID_ORDER, GCP_ERR_INVALID_RADIUS, GCP_ERR_INVALID_TOLERANCE, GCP_ERR_JSON_EXT,
    GCP_ERR_SYMLINK, MAX_GCP_SEARCH_RADIUS, MIN_GCP_SEARCH_RADIUS, NSSDA_Z_95_FACTOR,
};
pub use geotiff::{
    linear_units_geokey, parse_epsg_from_crs, write_geotiff_f32, write_geotiff_gray_u8,
    write_geotiff_rgb_u8, write_tfw_worldfile, GEOTIFF_NODATA_F32,
};
pub use ground_classify::{
    classify_ground_csf_in_place, classify_ground_csf_no_deltas, validate_csf_params, CsfParams,
    GroundClassifyResult, ASPRS_GROUND_CLASS, MAX_CSF_GRID_NODES,
};
pub use ids_audit::{
    audit_ifc_file, bcf_topics_from_ifc_audit, render_ifc_audit_html, HygieneFinding,
    IdsSpecResult, IfcAuditOptions, IfcAuditReport,
};
pub use ids_xml::{
    parse_ids_file, parse_ids_xml, IdsDocument, IdsFacet, IdsRestriction, IdsSpecification,
    IdsValueConstraint,
};
pub use ifc_export::{
    export_ifc43, validate_ifc_output_path, IfcExportOptions, IfcExportSummary, IfcFacilityKind,
};
pub use ifc_fix::{
    apply_ifc_safe_fixes, load_pset_fills, GuidRemap, IfcCrsFix, IfcFixOptions, IfcFixPatchLog,
    PsetFillSpec,
};
pub use ifc_step::{
    encode_ifc_guid, escape_step_string, format_step_real, format_step_vec2, format_step_vec3,
    ifc_guid_from_seed, StepId, StepWriter, IFC4X3_SCHEMA,
};
pub use ifc_step_read::{
    is_valid_ifc_guid, parse_ifc_file, parse_ifc_str, IfcClassificationItem, IfcCrsRecord,
    IfcIndexedEntity, IfcMapConversionRecord, IfcModelIndex, IfcPsetProp, StepEntity,
    IFC_GUID_CHARS,
};
pub use inventory::{
    default_inventory_path, discover_sibling_artifacts, input_sha256_mismatches,
    ProcessedInventory, ProcessedRunRecord,
};
pub use landxml_read::{parse_landxml_surface, parse_landxml_surface_str, SurfaceGridSampler};
pub use license::{
    active_verifying_key_hex, discover_and_verify_license, discover_license_path,
    try_load_verified_license, verify_license_file, verify_license_str, LicenseAttribution,
    LicenseFile, LicensePayload, VerifiedLicense, DEFAULT_LICENSE_FILENAME,
    DEFAULT_VERIFYING_KEY_HEX, ENV_LICENSE_PATH, ENV_VERIFYING_KEY_HEX, LICENSE_SCHEMA_V1,
};
pub use measure::{
    choose_measure_hit, measure_distance, nearest_dxf_point_to_world,
    nearest_dxf_point_to_world_with_mode, pick_nearest_dxf_to_ray, pick_nearest_dxf_to_ray_ex,
    pick_nearest_point_to_ray, pick_nearest_point_to_ray_ex, polygon_area_2d, DistanceMeasurement,
    DxfRayHit, PointMeasurement,
};
pub use mesh::{ClosestTriangleHit, MeshBvh, MeshElementMeta, MeshImportWarning, ReferenceMesh};
pub use mesh_diff::{
    attach_mesh_diff_scalar_fields, compute_cloud_to_mesh_diff, MeshDiffParams, MeshDiffResult,
    MeshDiffSummary, MeshElementDiffStats,
};
pub use mesh_io::{
    load_glb_mesh, load_gltf_mesh, load_obj_mesh, load_reference_mesh, parse_glb_bytes,
    parse_obj_str,
};
pub use mesh_io_ifc::{load_explicit_ifc_mesh, parse_explicit_ifc_str};
pub use multi_cloud::{
    append_cloud_to_composite, ensure_first_tile_record, receipt_tile_inputs,
    supported_tile_extension, validate_append_cloud_paths, write_bytes_atomic, ReceiptTileInput,
    TileRecord, ERR_APPEND_CONTROL_CHAR, ERR_APPEND_CRS_MISMATCH, ERR_APPEND_EMPTY_CLOUD,
    ERR_APPEND_EMPTY_PATH, ERR_APPEND_EMPTY_PATHS, ERR_APPEND_NON_FINITE, ERR_APPEND_NOT_FILE,
    ERR_APPEND_SYMLINK, ERR_APPEND_UNSUPPORTED_EXT, ERR_DUPLICATE_TILE,
};
pub use native_extract::{
    decrypt_verified_bundle_in_memory, discover_native_model_dir, discover_native_model_dir_exact,
    discover_native_model_dir_for_profile, load_and_verify_manifest, platform_model_data_dir,
    platform_model_data_dir_for_profile, platform_models_root_dir, run_native_extraction_cloud,
    run_native_extraction_cloud_with_profile, run_native_extraction_path,
    run_native_extraction_path_with_profile, slice_vert_tile_input, ModelManifest,
    NativeExtractionResult, OnnxModelEntry, VerifiedModelBundle, MANIFEST_FILENAME,
};
pub use native_vectorize::{
    vectorize_bev_outputs, vectorize_bev_outputs_with_license, NativeVectorSummary, NUM_PROBS,
};
pub use nilabs::{
    adapt_local, build_adapt_payload_from_qa, build_batch_items, detect_local_engine_launcher,
    detect_local_engine_launcher_in, fetch_local_adapters, list_local_adapters,
    preflight_narrow_ai, probe_engine_health, request_cloud_otp, run_batch_fifo,
    run_narrow_ai_extraction, sanitize_adapter_name, spawn_local_engine, submit_narrow_ai_job,
    validate_engine_url, verify_cloud_otp, AdaptGateRefusal, AdaptMetrics, AdaptOutcome,
    AdaptRequest, AdaptSuccess, AdapterList, AdapterListResponse, BatchItemState, BatchQueueItem,
    BgKlDrift, EngineHealth, ExtractionArtifacts, ExtractionProgress, NarrowAiConfig,
    NarrowAiJobOutcome, NarrowAiPreflight, NarrowAiTarget, NarrowAiWorkflow, OtpRequestOutcome,
    OtpVerifyOutcome, CLOUD_PACKS_URL, DEFAULT_CLOUD_ENGINE_URL, DEFAULT_LOCAL_ENGINE_URL,
    LOCAL_INSTALL_CMD, LOCAL_LICENSE_URL,
};
pub use nilm::{
    build_nilm_aad, decrypt_nilm_bytes, decrypt_nilm_file, encrypt_nilm_bytes, sha256_bytes,
    verify_feature_spec_hash, verify_sha256_bytes, NILM_FORMAT_V1, NILM_HEADER_LEN, NILM_MAGIC,
    NILM_NONCE_LEN, NILM_TAG_LEN,
};
pub use qa::{sha256_file, ExportParameters, QaDecision, QaFlag, QaQueue, QaStatus, Receipt};
pub use raster::{
    export_geotiff_raster, RasterParams, RasterProduct, RasterSummary, MAX_RASTER_PIXELS,
};
pub use scalar_field::{
    all_valid_bitset, apply_scalar_op, bake_scalar_rgb, is_valid_at, merge_scalar_fields,
    set_valid_bit, slice_valid_mask_by_bools, slice_valid_mask_by_indices, LasLayoutSlot,
    LasRoundtripMeta, OpaqueExtraBytes, ScalarColormap, ScalarField, ScalarHistogram,
    ScalarMergeOptions, ScalarOp, ScalarValues, MAX_LAS_EXTRA_NAME_BYTES, SCALAR_NODATA_U32,
};
pub use scalar_io::{
    attach_paired_valid_masks, export_cloud_ascii_with_scalars, export_cloud_las_laz_with_scalars,
    export_cloud_ply_with_scalars, extract_las_scalar_fields, load_ascii_scalar_fields,
    load_ascii_scalar_fields_with_mapping, parse_las_extra_bytes_vlr, LasExtraByteDesc,
    LasExtraChunkDecoder, LasPointAttrs, ScalarExportOptions, ScalarExportReport,
};
pub use scene::{
    f32_worst_case_error_m, merge_clouds, parse_matrix4x4_file, parse_matrix4x4_str,
    transform_cloud, validate_affine_matrix4x4, validate_cloud_name, MergeOptions, MergeResult,
    SceneCloud, SceneCloudSummary, SceneTree, TransformOptions, TransformResult, AFFINE_EPS,
    MAX_MERGE_HALF_EXTENT_M, MAX_SCENE_CLOUDS,
};
pub use scene_merge_io::{
    parse_matrix4x4_json, stream_merge_las_files, write_transformed_las_laz, StreamMergeOptions,
    StreamMergeReport, MAX_STREAM_LAS_SCALE_M,
};
pub use section::{normalize_azimuth_deg, SectionAlignment};
pub use segment::{
    crop_cloud_by_aabb, crop_cloud_by_box, mask_oriented_box, mask_screen_polygon,
    mask_visible_points, mask_world_xy_polygon, recompute_cloud_bounds, segment_cloud_by_polygon,
    split_cloud, subset_cloud, OrientedCropBox, SegmentKeep, ERR_CROP_BOX_AABB, ERR_CROP_BOX_SIZE,
    ERR_SEGMENT_EMPTY, ERR_SEGMENT_KEEP, ERR_SEGMENT_MASK_LEN, ERR_SEGMENT_NON_FINITE,
    ERR_SEGMENT_TOO_FEW_VERTICES, ERR_SEGMENT_TOO_MANY_VERTICES,
};
pub use sensor_profile::{
    detect_continuous_intensity_scene, detect_sensor_profile, detect_sensor_profile_cloud,
    detect_sensor_profile_scene, inspect_intensity_continuity, ResolvedProfile, SensorProfile,
    SensorProfileDecision, SensorProfileMetrics, MLS_MIN_DENSITY_PTS_PER_M2, MLS_MIN_OCC_10CM_PCT,
};
pub use sim_export::{export_sim_robotics_pack, SimExportOptions, SimExportSummary};
pub use sim_nav2::{
    generate_nav2_maps, Nav2MapArtifact, Nav2SliceOptions, NAV2_FREE, NAV2_OCCUPIED, NAV2_UNKNOWN,
};
pub use sor::{
    clear_sor_outliers, flag_statistical_outliers, SorStats, DEFAULT_SOR_K, DEFAULT_SOR_STD_RATIO,
    SOR_OUTLIER_BIT,
};
pub use spatial_index::{
    build_spatial_index, materialize_chunk_points, pick_nearest_point_indexed,
    quantize_chunk_points, CloudPointGpu16, SpatialChunkMeta, SpatialIndex,
    DEFAULT_SPATIAL_CHUNK_PTS, MAX_QUANTIZED_CHUNK_SPAN,
};
pub use subsample::{
    point_cloud_from_subsample_points, subsample_point_cloud, SubsampleMethod, SubsamplePoint,
    SubsampleSink, SubsampleStats, DEFAULT_SUBSAMPLE_SEED, MAX_SUBSAMPLE_COUNT,
};
pub use subsample_io::{subsample_las_path, subsample_loaded_cloud_to_path, SubsampleFileResult};
pub use surface::{
    atomic_write_bytes, build_bare_earth_surface, validate_surface_output_path, write_contours_dxf,
    write_landxml_1_2, BareEarthSurface, SurfaceParams, SurfaceSummary, CONTOUR_LAYER_MAJOR,
    CONTOUR_LAYER_MINOR, MAX_CONTOUR_LEVELS, MAX_SURFACE_GRID_CELLS, SURFACE_ERR_EMPTY_CLOUD,
    SURFACE_ERR_EMPTY_CONTOURS, SURFACE_ERR_EMPTY_SURFACE, SURFACE_ERR_GRID_TOO_LARGE,
    SURFACE_ERR_INVALID_CELL_SIZE, SURFACE_ERR_INVALID_CLASS, SURFACE_ERR_INVALID_CONTOUR_INTERVAL,
    SURFACE_ERR_INVALID_MAJOR_EVERY, SURFACE_ERR_INVALID_OUT_PATH, SURFACE_ERR_INVALID_PERCENTILE,
    SURFACE_ERR_NO_POINTS, SURFACE_ERR_TOO_MANY_CONTOUR_LEVELS,
};
pub use template_step::{
    CurbTemplate, SnappedTemplatePoint, TemplatePointDef, TemplateStationSample,
    TemplateStepSession,
};
pub use topo_head::{
    detect_scene_topo_assets, discover_topo_head_onnx, nms_topo_detections,
    sample_polyline_candidates, TopoAssetDetection, DEFAULT_TOPO_HEAD_FILENAME,
    DEFAULT_TOPO_MODEL_SUBDIR, ENV_TOPO_HEAD_ONNX, TOPO_CLASSES, TOPO_MIN_CONF, TOPO_NMS_RADIUS_M,
    TOPO_QA_MIN_CONF, TOPO_STRIDE_M,
};
pub use tzf::{
    build_point_cloud_from_world_points, decode_tzf_points_world, load_tzf_bytes, load_tzf_path,
    tzf_crs_info, TZF_CRS_LABEL,
};
pub use undo_budget::{
    default_undo_budget_bytes, detect_host_ram_bytes, enforce_tier2_undo_budget,
    point_buffer_bytes, unique_retained_bytes, UndoBudgetReport, ENV_UNDO_BUDGET_MB,
    UNDO_BUDGET_MAX_BYTES, UNDO_BUDGET_MIN_BYTES,
};
pub use units::{
    convert_scale_factor, parse_linear_unit, try_scale_dxf_document, validate_crs_label,
    validate_export_dxf_path, write_file_atomic, LinearUnit, ERR_EMPTY_DXF_EXPORT,
    ERR_INVALID_CRS_LABEL, ERR_INVALID_EXPORT_UNITS, ERR_INVALID_LINEAR_UNIT_PREFIX,
    ERR_INVALID_SOURCE_UNITS, ERR_NON_FINITE_SCALE, ERR_UNKNOWN_SOURCE_UNITS_FOR_EXPORT,
    INTL_FT_TO_M, MAX_CRS_LABEL_LEN, SET_UNITS_PARAM_CRS_LABEL, SET_UNITS_PARAM_EXPORT,
    SET_UNITS_PARAM_KEYS, SET_UNITS_PARAM_SOURCE, US_FT_TO_M,
};
pub use update_check::{
    check_for_update_live, check_for_update_with_fetcher, current_unix_secs,
    default_update_prefs_path, detect_winget_install, disabled_reason, env_or_mode_disable_reason,
    fetch_github_latest_release_http, is_newer_release, is_truthy_env, is_winget_install_path,
    load_update_prefs, parse_github_latest_release_json, parse_stable_semver, save_update_prefs,
    should_perform_network_check, update_user_agent, validate_release_page_url,
    visible_update_for_prefs, AvailableUpdate, SemVer, UpdateCheckContext, UpdateCheckOutcome,
    UpdateCheckPrefs, UpdateDisableReason, CHECK_INTERVAL_SECS, DEFAULT_RELEASE_PAGE_URL,
    ENV_AIRGAP, ENV_AIR_GAPPED, ENV_NO_UPDATE_CHECK, ENV_OFFLINE, ENV_UPDATE_PREFS_PATH,
    GITHUB_LATEST_RELEASE_URL, MAX_UPDATE_RESPONSE_BYTES, RELEASE_URL_PREFIX,
    UPDATE_HTTP_TIMEOUT_SECS, WINGET_UPGRADE_CMD,
};
pub use volume::{
    compute_earthwork_volume, VolumeBaseMode, VolumeCell, VolumeParams, VolumeResult,
    MAX_VOLUME_CELLS,
};
pub use volume_io::{
    parse_polygon_file, write_volume_boundary_dxf, write_volume_report_csv,
    write_volume_report_json,
};
pub use x9::{
    download_x9_scan_tzf, fetch_x9_mission, fetch_x9_next_station_plan, fetch_x9_projects,
    fetch_x9_registration, fetch_x9_scans, fetch_x9_status, probe_x9_health,
    propose_x9_next_station, sign_off_x9_mission, trigger_x9_scan, x9_endpoint_url, X9BridgeConfig,
    X9BridgeInfo, X9FaceCoverage, X9Health, X9Job, X9Landmark, X9Leveling, X9Mission,
    X9MissionTarget, X9NextStation, X9NextStationCandidate, X9NextStationMarker, X9NextStationPlan,
    X9NextStationRequest, X9Project, X9RegisteredStation, X9Registration, X9RegistrationPair,
    X9ScanRequest, X9ScanSummary, X9ScannerInfo, X9StationChecks, X9Status, X9Wall,
    DEFAULT_X9_BRIDGE_URL,
};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum PccError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("LAS/LAZ read error: {0}")]
    Las(#[from] las::Error),
    #[error("Serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Invalid spatial data: {0}")]
    InvalidData(String),
    #[error("Narrow AI engine unavailable: {0}")]
    EngineUnavailable(String),
    #[error("Operation cancelled: {0}")]
    Cancelled(String),
}

impl From<pcc_features::FeaturesError> for PccError {
    fn from(err: pcc_features::FeaturesError) -> Self {
        match err {
            pcc_features::FeaturesError::InvalidData(msg) => PccError::InvalidData(msg),
        }
    }
}

pub type Result<T> = std::result::Result<T, PccError>;
