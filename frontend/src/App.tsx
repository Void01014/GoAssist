import { useCallback, useEffect, useState } from "react";
import { ChevronDown, ChevronRight, LogOut, Send, Terminal } from "lucide-react";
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

export function App() {
  const [token, setToken] = useState<string>(() => localStorage.getItem("goassist_token") || "");
  const [user, setUser] = useState<UserPublic | null>(null);
  const [sessionId] = useState<string>(() => `sess-${crypto.randomUUID().slice(0, 8)}`);
  const [activeTab, setActiveTab] = useState<"workbench" | "history">("workbench");

  const [prompt, setPrompt] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [godotStatus, setGodotStatus] = useState<GodotStatusResponse | null>(null);
  const [mlInfo, setMlInfo] = useState<Record<string, unknown> | null>(null);
  const [result, setResult] = useState<GoAssistResponse | null>(null);
  const [turns, setTurns] = useState<SessionTurn[]>([]);
  const [showDiagnostics, setShowDiagnostics] = useState(false);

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
    setShowDiagnostics(false);
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!prompt.trim() || !token) return;
    setLoading(true);
    setError("");
    try {
      const res = await submitAssist(token, prompt, sessionId);
      setResult(res);
      setShowDiagnostics(false);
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
    <div className="min-h-screen bg-terminal-grid text-neutral-100 flex flex-col">
      <header className="sticky top-0 z-20 border-b border-neutral-800/90 bg-[#050505]/90 backdrop-blur-md px-5 py-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="h-8 w-8 rounded-lg bg-white text-black flex items-center justify-center shadow-[0_0_20px_rgba(255,255,255,0.12)]">
            <Terminal className="w-4 h-4 stroke-[2.2]" />
          </div>
          <div className="flex items-baseline gap-2">
            <span className="font-mono font-semibold text-sm tracking-tight text-white">
              GoAssist
            </span>
            <span className="font-mono text-[11px] text-neutral-500">~/godot4</span>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <div className="flex rounded-lg bg-[#0a0a0a] p-1 text-xs font-mono border border-neutral-800">
            <button
              type="button"
              onClick={() => setActiveTab("workbench")}
              className={`px-3 py-1 rounded-md transition-all duration-150 ${
                activeTab === "workbench"
                  ? "bg-white text-black font-medium shadow-sm"
                  : "text-neutral-400 hover:text-white"
              }`}
            >
              Workbench
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("history")}
              className={`px-3 py-1 rounded-md transition-all duration-150 ${
                activeTab === "history"
                  ? "bg-white text-black font-medium shadow-sm"
                  : "text-neutral-400 hover:text-white"
              }`}
            >
              History ({turns.length})
            </button>
          </div>

          <div className="text-xs font-mono text-neutral-500 hidden sm:block">
            {user?.email}
          </div>
          <button
            type="button"
            onClick={handleLogout}
            className="p-2 rounded-lg border border-neutral-800 bg-[#0a0a0a] hover:bg-neutral-900 hover:border-neutral-600 text-neutral-400 hover:text-white transition"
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
                className="terminal-panel rounded-xl p-4 space-y-3 transition-colors"
              >
                <div className="flex items-center justify-between">
                  <label
                    htmlFor="goassist-prompt"
                    className="font-mono text-xs text-neutral-400 tracking-wide"
                  >
                    <span className="text-white">goassist@godot4</span>
                    <span className="text-neutral-600">:</span>
                    <span className="text-neutral-400">~</span>
                    <span className="text-white">$</span>
                    <span className="ml-2 text-neutral-500">command</span>
                  </label>
                </div>

                <textarea
                  id="goassist-prompt"
                  rows={3}
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  onKeyDown={(e) => {
                    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                      e.preventDefault();
                      void handleSubmit(e as unknown as React.FormEvent);
                    }
                  }}
                  placeholder="Describe the Godot 4 nodes, signals, or GDScript behavior you want to build..."
                  className="w-full rounded-lg border border-neutral-800 bg-[#080808] p-3 font-mono text-sm text-neutral-100 placeholder-neutral-600 focus:border-white/50 focus:outline-none focus:ring-1 focus:ring-white/20 transition resize-y"
                />

                {error && (
                  <div className="rounded-lg border border-dashed border-neutral-500 bg-[#0a0a0a] px-3 py-2 font-mono text-xs text-neutral-200">
                    [ERR] {error}
                  </div>
                )}

                <div className="flex items-center justify-end gap-3">
                  <span className="font-mono text-[10px] text-neutral-600 hidden sm:inline">
                    Ctrl+Enter to run
                  </span>
                  <button
                    type="submit"
                    disabled={loading || !prompt.trim()}
                    className="inline-flex items-center gap-2 rounded-lg bg-white hover:bg-neutral-200 disabled:opacity-40 disabled:hover:bg-white px-4 py-2 font-mono text-xs font-semibold text-black transition-all duration-150"
                  >
                    <Send className="w-3.5 h-3.5" />
                    {loading ? "executing..." : "Run"}
                  </button>
                </div>
              </form>

              {result && (
                <div className="space-y-3">
                  <GDScriptViewer
                    scriptPath={result.script_path}
                    scriptContent={result.generated_script}
                    verdict={result.review_verdict}
                  />

                  <div className="terminal-panel rounded-xl overflow-hidden">
                    <button
                      type="button"
                      onClick={() => setShowDiagnostics((v) => !v)}
                      className="w-full px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-left hover:bg-white/[0.03] transition"
                    >
                      <span className="inline-flex items-center gap-2 font-mono text-xs text-neutral-200">
                        {showDiagnostics ? (
                          <ChevronDown className="w-3.5 h-3.5 text-white" />
                        ) : (
                          <ChevronRight className="w-3.5 h-3.5 text-neutral-500" />
                        )}
                        <span className="text-neutral-500">&gt;</span> Diagnostics
                      </span>
                      <span className="font-mono text-[11px] text-neutral-500">
                        {result.agent_trace.length} agents · {result.mcp_tool_calls.length} tools ·{" "}
                        {result.rag_docs.length} docs
                      </span>
                    </button>

                    {showDiagnostics && (
                      <div className="border-t border-neutral-800 p-4 space-y-4 bg-[#080808]/60">
                        <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-neutral-800/80 font-mono text-[11px] text-neutral-500">
                          <span>Active ML: {String(mlInfo?.active_model || "unknown")}</span>
                          <span>Session: {sessionId}</span>
                        </div>

                        <MLTriageBadge prediction={result.ml_prediction} />

                        <AgentStepper
                          steps={result.agent_trace}
                          retryCount={result.retry_count}
                        />

                        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
                          <MCPAuditLog calls={result.mcp_tool_calls} />
                          <RAGSourcesPanel docs={result.rag_docs} />
                        </div>
                      </div>
                    )}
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
