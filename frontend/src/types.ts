export interface UserPublic {
  id: number;
  email: string;
  full_name: string;
  role: "developer" | "admin";
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  expires_in_minutes: number;
  user: UserPublic;
}

export interface MLPrediction {
  intent: string;
  confidence: number;
  complexity: "low" | "medium" | "high";
  inference_time_ms: number;
  model_name: string;
  probabilities: Record<string, number>;
}

export interface RAGDocument {
  doc_id: string;
  class_name: string;
  section: string;
  godot_version: string;
  source_url: string;
  content: string;
  score: number;
}

export interface ToolCallRecord {
  tool_name: string;
  arguments: Record<string, unknown>;
  success: boolean;
  duration_ms: number;
  summary: string;
  error: string;
}

export interface ReviewIssue {
  severity: "error" | "warning";
  code: string;
  line: number;
  message: string;
  suggestion: string;
}

export interface ReviewVerdict {
  status: "APPROVED" | "NEEDS_REVISION" | "UNCERTAIN";
  confidence: number;
  route_target: string;
  issues: ReviewIssue[];
  fix_instructions: string;
  godot3_regressions_found: number;
  scene_tree_verified: boolean;
}

export interface AgentTraceStep {
  agent_name: string;
  role: string;
  status: "completed" | "retrying" | "warning" | "failed";
  duration_ms: number;
  attempt: number;
  summary: string;
  output_payload: Record<string, unknown>;
  timestamp: string;
}

export interface SceneNodeInfo {
  name: string;
  type: string;
  path: string;
  script: string;
  properties: Record<string, unknown>;
  children: SceneNodeInfo[];
}

export interface SceneTreePayload {
  has_scene: boolean;
  scene_path: string;
  root: SceneNodeInfo | null;
}

export interface GodotStatusResponse {
  connected: boolean;
  engine: {
    status: string;
    engine: string;
    engine_version?: string;
    mode?: string;
    detail?: string;
  };
  scene_tree: SceneTreePayload;
}

export interface GoAssistResponse {
  session_id: string;
  sanitized_prompt: string;
  ml_prediction: MLPrediction;
  generated_script: string;
  script_path: string;
  review_verdict: ReviewVerdict;
  retry_count: number;
  rag_docs: RAGDocument[];
  scene_tree: SceneTreePayload;
  mcp_tool_calls: ToolCallRecord[];
  agent_trace: AgentTraceStep[];
  llm_usage: {
    backend: string;
    model: string;
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
    latency_ms: number;
  };
  guardrail_warnings: string[];
  final_response: string;
}

export interface SessionTurn {
  prompt: string;
  intent: string;
  script_path: string;
  generated_script: string;
  review_status: string;
  summary: string;
  timestamp: number;
}
