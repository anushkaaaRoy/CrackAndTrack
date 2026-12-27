export type Observation = {
  id: string;
  source_type: "image" | "video";
  evidence_path: string;
  annotated_path?: string;
  latitude?: number;
  longitude?: number;
  gps_accuracy_m?: number;
  location_source: string;
  observed_at: string;
  timestamp_source: string;
  created_at: string;
  detection_count: number;
  confidence: number;
  severity: string;
  area_ratio: number;
  verification_status: string;
  priority: string;
  priority_reasons: string;
  review_notes: string;
  processing_status: string;
  processing_progress: number;
  processing_error: string;
  model_mode: string;
  track_count: number;
  inference_time_ms: number;
  model_name: string;
  model_version: string;
};

export type DuplicateCandidate = {
  id: string;
  distance_m: number;
  time_delta_hours: number;
  first: { id: string; observed_at: string; severity: string; source_type: string };
  second: { id: string; observed_at: string; severity: string; source_type: string };
};
