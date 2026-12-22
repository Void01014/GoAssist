import { useCallback, useEffect, useState } from "react";
import { Gamepad2, LogOut, Send, Sparkles } from "lucide-react";
import {
  fetchGodotStatus,
  fetchMe,
  fetchMLInfo,
  fetchSessionHistory,
  submitAssist,
} from "./api/client";
import { AgentStepper } from "./components/AgentStepper";
import { AuthModal } from "./components/AuthModal";
import { GDScriptViewer } from "./components/GDScriptViewer";
import { MCPAuditLog } from "./components/MCPAuditLog";
import { MLTriageBadge } from "./components/MLTriageBadge";
import { RAGSourcesPanel } from "./components/RAGSourcesPanel";
import { SceneTreePanel } from "./components/SceneTreePanel";
import { SessionHistoryTab } from "./components/SessionHistoryTab";
import type {
  GoAssistResponse,
  GodotStatusResponse,
  SessionTurn,
  TokenResponse,
  UserPublic,
} from "./types";

const SAMPLE_PROMPTS = [
  "Create a 2D player CharacterBody2D with CollisionShape2D and WASD movement script",
  "Add a CanvasLayer HUD with ScoreLabel and StartButton connected via pressed signal",
  "Create an Area2D coin pickup with CollisionShape2D and body_entered signal",
];

export function App() {
  const [token, setToken] = useState<string>(() => localStorage.getItem("goassist_token") || "");
  const [user, setUser] = useState<UserPublic | null>(null);
  const [sessionId] = useState<string>(() => `sess-${crypto.randomUUID().slice(0, 8)}`);
  const [activeTab, setActiveTab] = useState<"workbench" | "history">("workbench");

  const [prompt, setPrompt] = useState(SAMPLE_PROMPTS[0]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [godotStatus, setGodotStatus] = useState<GodotStatusResponse | null>(null);
  const [mlInfo, setMlInfo] = useState<Record<string, unknown> | null>(null);
  const [result, setResult] = useState<GoAssistResponse | null>(null);
  const [turns, setTurns] = useState<SessionTurn[]>([]);

  const refreshStatus = useCallback(async () => {
    try {
      const [gStatus, mlMeta] = await Promise.all([fetchGodotStatus(), fetchMLInfo()]);
      setGodotStatus(gStatus);
      setMlInfo(mlMeta);
    } catch {
      // keep existing status on transient poll error
    }
  }, []);

  useEffect(() => {
    if (!token) return;
    fetchMe(token)
      .then(setUser)
      .catch(() => {
        localStorage.removeItem("goassist_token");
        setToken("");
        setUser(null);
      });
    void refreshStatus();
  }, [token, refreshStatus]);

  function handleAuthenticated(auth: TokenResponse) {
    localStorage.setItem("goassist_token", auth.access_token);
    setToken(auth.access_token);
    setUser(auth.user);
  }

  function handleLogout() {
    localStorage.removeItem("goassist_token");
    setToken("");
    setUser(null);
    setResult(null);
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!prompt.trim() || !token) return;
    setLoading(true);
    setError("");
    try {
      const res = await submitAssist(token, prompt, sessionId);
      setResult(res);
      const [hist] = await Promise.all([
        fetchSessionHistory(token, sessionId),
        refreshStatus(),
      ]);
      setTurns(hist.turns);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Request failed");
    } finally {
      setLoading(false);
    }
  }

  if (!token) {
    return <AuthModal onAuthenticated={handleAuthenticated} />;
  }

  return (
    <div className="min-h-screen bg-[#0b0f17] text-slate-100 flex flex-col">
      <header className="border-b border-slate-800 bg-slate-950/80 backdrop-blur px-5 py-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="h-9 w-9 rounded-lg bg-sky-500/15 border border-sky-500/30 flex items-center justify-center text-sky-400">
            <Gamepad2 className="w-5 h-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="font-semibold text-white">GoAssist</span>
              <span className="text-[10px] px-2 py-0.5 rounded-full bg-sky-500/15 text-sky-300 border border-sky-500/30">
                Godot 4.3 MCP + LangGraph
              </span>
            </div>
            <p className="text-[11px] text-slate-400">
              Active ML: {String(mlInfo?.active_model || "loading")} · Session: {sessionId}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <div className="flex rounded-lg bg-slate-900 p-1 text-xs border border-slate-800">
            <button
              type="button"
              onClick={() => setActiveTab("workbench")}
              className={`px-3 py-1 rounded-md transition ${
                activeTab === "workbench" ? "bg-sky-600 text-white" : "text-slate-400 hover:text-white"
              }`}
            >
              Workbench
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("history")}
              className={`px-3 py-1 rounded-md transition ${
                activeTab === "history" ? "bg-sky-600 text-white" : "text-slate-400 hover:text-white"
              }`}
            >
              Session History ({turns.length})
            </button>
          </div>

          <div className="text-xs text-slate-400 hidden sm:block">
            {user?.email}
          </div>
          <button
            type="button"
            onClick={handleLogout}
            className="p-2 rounded-lg border border-slate-800 hover:bg-slate-800 text-slate-400 hover:text-white transition"
            title="Sign Out"
          >
            <LogOut className="w-4 h-4" />
          </button>
        </div>
      </header>

      <main className="flex-1 max-w-[1440px] w-full mx-auto p-4 grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-3">
          <SceneTreePanel status={godotStatus} onRefresh={() => void refreshStatus()} />
        </div>

        <div className="lg:col-span-9 space-y-4">
          {activeTab === "history" ? (
            <SessionHistoryTab turns={turns} />
          ) : (
            <>
              <form
                onSubmit={handleSubmit}
                className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                    <Sparkles className="w-3.5 h-3.5 text-sky-400" />
                    Godot 4 Developer Prompt
                  </span>
                  <div className="flex flex-wrap gap-1.5">
                    {SAMPLE_PROMPTS.map((sample, i) => (
                      <button
                        key={i}
                        type="button"
                        onClick={() => setPrompt(sample)}
                        className="text-[11px] px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 transition"
                      >
                        Preset {i + 1}
                      </button>
                    ))}
                  </div>
                </div>

                <textarea
                  rows={3}
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  placeholder="Describe the Godot 4 scene nodes, signals, or GDScript behavior..."
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 p-3 text-sm text-white placeholder-slate-500 focus:border-sky-500 focus:outline-none"
                />

                {error && (
                  <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
                    {error}
                  </div>
                )}

                <div className="flex items-center justify-between">
                  <span className="text-[11px] text-slate-500">
                    Scene mutations go strictly through atomic Godot MCP tools (zero raw .tscn edits).
                  </span>
                  <button
                    type="submit"
                    disabled={loading}
                    className="inline-flex items-center gap-2 rounded-lg bg-sky-600 hover:bg-sky-500 disabled:opacity-50 px-4 py-2 text-xs font-semibold text-white transition"
                  >
                    <Send className="w-3.5 h-3.5" />
                    {loading ? "Running 4 Agents..." : "Run GoAssist Pipeline"}
                  </button>
                </div>
              </form>

              {result && (
                <div className="space-y-4">
                  <MLTriageBadge prediction={result.ml_prediction} />

                  <AgentStepper
                    steps={result.agent_trace}
                    retryCount={result.retry_count}
                  />

                  <GDScriptViewer
                    scriptPath={result.script_path}
                    scriptContent={result.generated_script}
                    verdict={result.review_verdict}
                  />

                  <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
                    <MCPAuditLog calls={result.mcp_tool_calls} />
                    <RAGSourcesPanel docs={result.rag_docs} />
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </main>
    </div>
  );
}

export default App;
