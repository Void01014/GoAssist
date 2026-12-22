import type {
  GoAssistResponse,
  GodotStatusResponse,
  SessionTurn,
  TokenResponse,
  UserPublic,
} from "../types";

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) || "";

async function requestJson<T>(path: string, options: RequestInit = {}): Promise<T> {
  const resp = await fetch(`${API_BASE}${path}`, options);
  if (!resp.ok) {
    let message = `HTTP ${resp.status}`;
    try {
      const data = (await resp.json()) as { detail?: string };
      if (data.detail) message = data.detail;
    } catch {
      // ignore json parse failure
    }
    throw new Error(message);
  }
  return (await resp.json()) as T;
}

export async function registerUser(
  email: string,
  password: string,
  fullName: string
): Promise<TokenResponse> {
  return requestJson<TokenResponse>("/api/v1/auth/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password, full_name: fullName }),
  });
}

export async function loginUser(email: string, password: string): Promise<TokenResponse> {
  const body = new URLSearchParams({ username: email, password });
  return requestJson<TokenResponse>("/api/v1/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body,
  });
}

export async function fetchMe(token: string): Promise<UserPublic> {
  return requestJson<UserPublic>("/api/v1/auth/me", {
    headers: { Authorization: `Bearer ${token}` },
  });
}

export async function fetchGodotStatus(): Promise<GodotStatusResponse> {
  return requestJson<GodotStatusResponse>("/api/v1/godot/status");
}

export async function fetchMLInfo(): Promise<Record<string, unknown>> {
  return requestJson<Record<string, unknown>>("/api/v1/ml/info");
}

export async function submitAssist(
  token: string,
  prompt: string,
  sessionId?: string
): Promise<GoAssistResponse> {
  return requestJson<GoAssistResponse>("/api/v1/assist", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify({ prompt, session_id: sessionId }),
  });
}

export async function fetchSessionHistory(
  token: string,
  sessionId: string
): Promise<{ session_id: string; turns: SessionTurn[]; turn_count: number }> {
  return requestJson("/api/v1/sessions/" + encodeURIComponent(sessionId), {
    headers: { Authorization: `Bearer ${token}` },
  });
}
