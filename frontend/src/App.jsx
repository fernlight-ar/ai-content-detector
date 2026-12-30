import { useRef, useState } from "react";
import JSZip from "jszip";
import "./App.css";

const API_URL = "http://127.0.0.1:8000";

const LANGUAGE_MAP = {
  py: "python",
  java: "java",
  c: "c",
  cpp: "c++",
  h: "c",
  hpp: "c++",
  js: "javascript",
  jsx: "javascript",
  ts: "javascript",
  tsx: "javascript",
};

const CODE_PATTERN = /\.(py|java|c|cpp|h|hpp|js|jsx|ts|tsx)$/i;

function getLanguage(filename) {
  const extension = filename.split(".").pop().toLowerCase();
  return LANGUAGE_MAP[extension] || null;
}

function App() {
  const [activeMode, setActiveMode] = useState("paste");
  const [code, setCode] = useState("");
  const [language, setLanguage] = useState("python");
  const [selectedFiles, setSelectedFiles] = useState([]);
  const [notice, setNotice] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const fileInputRef = useRef(null);
  const folderInputRef = useRef(null);
  const zipInputRef = useRef(null);

  const handleFiles = (fileList) => {
    const files = Array.from(fileList || []);

    const supported = files.filter((file) =>
      CODE_PATTERN.test(file.name)
    );

    setSelectedFiles(supported);
    setResult(null);

    if (supported.length === 0) {
      setNotice("No supported source code files found.");
      return;
    }

    setNotice(`${supported.length} supported files selected.`);
  };

  const handleZip = async (fileList) => {
    const file = fileList?.[0];

    setSelectedFiles([]);
    setResult(null);
    setNotice("");

    if (!file) return;

    if (!file.name.toLowerCase().endsWith(".zip")) {
      setNotice("Please select a ZIP file.");
      return;
    }

    if (file.size > 1024 * 1024 * 1024) {
      setNotice("ZIP file must not exceed 1 GB.");
      return;
    }

    setLoading(true);

    try {
      const zip = await JSZip.loadAsync(file);
      const supported = [];

      zip.forEach((path, entry) => {
        if (
          !entry.dir &&
          CODE_PATTERN.test(path) &&
          !path.includes("node_modules/") &&
          !path.includes(".git/") &&
          !path.includes(".venv/") &&
          !path.includes("__pycache__/")
        ) {
          supported.push({
            name: path,
            zipEntry: entry,
          });
        }
      });

      if (supported.length === 0) {
        setNotice("No supported code files found inside ZIP.");
        return;
      }

      if (supported.length > 100) {
        setNotice("Maximum 100 supported files are allowed.");
        return;
      }

      setSelectedFiles(supported);

      setNotice(
        `${file.name} loaded. ${supported.length} supported files found.`
      );
    } catch (error) {
      setNotice("Unable to open ZIP file: " + error.message);
    } finally {
      setLoading(false);
    }
  };

  const analyzeSingleCode = async (
    sourceCode,
    selectedLanguage,
    filename
  ) => {
    const response = await fetch(`${API_URL}/api/v1/predict`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        code: sourceCode,
        language: selectedLanguage,
      }),
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || "Analysis request failed.");
    }

    return {
      ...data,
      filename: filename,
    };
  };

  const handleAnalyze = async () => {
    if (activeMode === "paste" && !code.trim()) {
      setNotice("Please paste some code first.");
      return;
    }

    if (activeMode !== "paste" && selectedFiles.length === 0) {
      setNotice("Please select files first.");
      return;
    }

    if (selectedFiles.length > 100) {
      setNotice("Maximum 100 files are allowed.");
      return;
    }

    setLoading(true);
    setNotice("");
    setResult(null);

    try {
      if (activeMode === "paste") {
        const extension =
          language === "javascript"
            ? "js"
            : language === "c++"
            ? "cpp"
            : language;

        const prediction = await analyzeSingleCode(
          code,
          language,
          `pasted_code.${extension}`
        );

        setResult({
          results: [prediction],
          total_files: 1,
        });

        setNotice("Code analysis completed successfully.");
      } else {
        const results = [];
        const errors = [];

        for (const file of selectedFiles) {
          try {
            const fileLanguage = getLanguage(file.name);

            if (!fileLanguage) {
              errors.push(`${file.name}: Unsupported language`);
              continue;
            }

            let sourceCode;

            if (file.zipEntry) {
              sourceCode = await file.zipEntry.async("string");
            } else {
              sourceCode = await file.text();
            }

            if (!sourceCode.trim()) {
              errors.push(`${file.name}: Empty file`);
              continue;
            }

            const prediction = await analyzeSingleCode(
              sourceCode,
              fileLanguage,
              file.webkitRelativePath || file.name
            );

            results.push(prediction);
          } catch (error) {
            errors.push(`${file.name}: ${error.message}`);
          }
        }

        setResult({
          results,
          total_files: selectedFiles.length,
          errors,
        });

        setNotice(
          `${results.length} of ${selectedFiles.length} files analyzed successfully.`
        );
      }
    } catch (error) {
      setNotice("Backend Error: " + error.message);
    } finally {
      setLoading(false);
    }
  };

  const changeMode = (mode) => {
    setActiveMode(mode);
    setSelectedFiles([]);
    setNotice("");
    setResult(null);
  };

  return (
    <div className="app-container">
      <header className="navbar">
        <div className="brand">
          <div className="brand-icon">AI</div>

          <div>
            <h2>Code<span>Detect</span></h2>
            <p>INTELLIGENT CODE ANALYSIS</p>
          </div>
        </div>

        <div className="nav-status">
          <span className="status-dot"></span>
          Frontend Active
        </div>
      </header>

      <main className="main-content">
        <section className="hero">
          <div className="eyebrow">
            AI-POWERED CODE ANALYSIS
          </div>

          <h1>
            Discover who wrote
            <br />
            <span>your code.</span>
          </h1>

          <p>
            Analyze source code and project files to estimate
            whether the code is AI-generated or human-written.
          </p>
        </section>

        <section className="workspace">
          <div className="input-panel">
            <div className="panel-heading">
              <div>
                <h3>Submit Your Code</h3>
                <p>Choose your input method.</p>
              </div>

              <span className="step-label">STEP 01</span>
            </div>

            <div className="mode-selector">
              <button
                className={activeMode === "paste" ? "mode active" : "mode"}
                onClick={() => changeMode("paste")}
                disabled={loading}
              >
                Paste Code
              </button>

              <button
                className={activeMode === "file" ? "mode active" : "mode"}
                onClick={() => changeMode("file")}
                disabled={loading}
              >
                Upload File
              </button>

              <button
                className={activeMode === "folder" ? "mode active" : "mode"}
                onClick={() => changeMode("folder")}
                disabled={loading}
              >
                Upload Folder
              </button>

              <button
                className={activeMode === "zip" ? "mode active" : "mode"}
                onClick={() => changeMode("zip")}
                disabled={loading}
              >
                Upload ZIP
              </button>
            </div>

            {activeMode === "paste" && (
              <div className="editor-section">
                <div className="editor-toolbar">
                  <span>Source Code Editor</span>
                  <span>Plain Text</span>
                </div>

                <div
                  style={{
                    padding: "12px 15px",
                    background: "#141c30",
                  }}
                >
                  <label
                    style={{
                      fontSize: "12px",
                      color: "#aab4c9",
                    }}
                  >
                    Select Programming Language
                  </label>

                  <select
                    value={language}
                    onChange={(e) => {
                      setLanguage(e.target.value);
                      setResult(null);
                    }}
                    style={{
                      display: "block",
                      width: "100%",
                      marginTop: "8px",
                      padding: "10px",
                      borderRadius: "7px",
                      background: "#0c1220",
                      color: "#edf0fa",
                      border: "1px solid #303950",
                    }}
                  >
                    <option value="python">Python</option>
                    <option value="javascript">JavaScript</option>
                    <option value="java">Java</option>
                    <option value="c">C</option>
                    <option value="c++">C++</option>
                  </select>
                </div>

                <textarea
                  value={code}
                  onChange={(e) => {
                    setCode(e.target.value);
                    setResult(null);
                  }}
                  placeholder="// Paste your source code here..."
                  spellCheck={false}
                />

                <div className="editor-footer">
                  <span>{code.length} characters</span>
                  <span>{language.toUpperCase()}</span>
                </div>
              </div>
            )}

            {activeMode === "file" && (
              <div className="upload-section">
                <div className="upload-icon">↑</div>

                <h3>Upload Source Code File</h3>
                <p>Select a supported source-code file.</p>

                <button
                  className="browse-button"
                  onClick={() => fileInputRef.current.click()}
                >
                  Browse Files
                </button>

                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".py,.js,.jsx,.ts,.tsx,.java,.c,.cpp,.h,.hpp"
                  hidden
                  onChange={(e) => {
                    handleFiles(e.target.files);
                    e.target.value = "";
                  }}
                />
              </div>
            )}

            {activeMode === "folder" && (
              <div className="upload-section">
                <div className="upload-icon">▣</div>

                <h3>Upload Complete Project</h3>

                <p>
                  Select a folder containing supported source-code files.
                </p>

                <button
                  className="browse-button"
                  onClick={() => folderInputRef.current.click()}
                >
                  Browse Project Folder
                </button>

                <input
                  ref={folderInputRef}
                  type="file"
                  webkitdirectory=""
                  directory=""
                  multiple
                  hidden
                  onChange={(e) => {
                    handleFiles(e.target.files);
                    e.target.value = "";
                  }}
                />
              </div>
            )}

            {activeMode === "zip" && (
              <div className="upload-section">
                <div className="upload-icon">ZIP</div>

                <h3>Upload ZIP Project</h3>

                <p>
                  Select a ZIP file to analyze the source code
                  inside it. Maximum ZIP size: 1 GB.
                </p>

                <button
                  className="browse-button"
                  onClick={() => zipInputRef.current.click()}
                  disabled={loading}
                >
                  Browse ZIP File
                </button>

                <input
                  ref={zipInputRef}
                  type="file"
                  accept=".zip"
                  hidden
                  onChange={(e) => {
                    handleZip(e.target.files);
                    e.target.value = "";
                  }}
                />
              </div>
            )}

            {selectedFiles.length > 0 && (
              <div className="file-list">
                <div className="file-list-heading">
                  <strong>Selected Files</strong>
                  <span>{selectedFiles.length} files</span>
                </div>

                {selectedFiles.slice(0, 5).map((file, index) => (
                  <div className="file-item" key={index}>
                    <span className="file-symbol">■</span>

                    <span className="file-name">
                      {file.webkitRelativePath || file.name}
                    </span>
                  </div>
                ))}

                {selectedFiles.length > 5 && (
                  <p className="more-files">
                    And {selectedFiles.length - 5} more files...
                  </p>
                )}
              </div>
            )}

            {notice && <div className="notice">{notice}</div>}

            <button
              className="analyze-button"
              onClick={handleAnalyze}
              disabled={loading}
            >
              {loading ? "Processing..." : "Analyze Code →"}
            </button>

            <p className="privacy-note">
              Input is processed by your local Python backend.
            </p>
          </div>

          <aside className="result-panel">
            <div className="panel-heading">
              <div>
                <h3>Analysis Report</h3>
                <p>Backend prediction results.</p>
              </div>
            </div>

            {result ? (
              <div className="result-placeholder">
                <div className="result-graphic">
                  <div className="graphic-circle">✓</div>
                </div>

                <h3>Analysis Completed</h3>

                <p>
                  {result.results.length} of {result.total_files}
                  {" "}files successfully analyzed.
                </p>

                <div
                  className="result-stats"
                  style={{ width: "100%" }}
                >
                  {result.results.map((item, index) => (
                    <div
                      key={`${item.filename}-${index}`}
                      style={{
                        padding: "15px 0",
                        borderBottom: "1px solid #303950",
                        textAlign: "left",
                      }}
                    >
                      <strong
                        style={{
                          display: "block",
                          color: "#c9baff",
                          overflowWrap: "anywhere",
                        }}
                      >
                        {item.filename}
                      </strong>

                      <div className="stat-item">
                        <span>Language</span>
                        <strong>{item.language}</strong>
                      </div>

                      <div className="stat-item">
                        <span>Prediction</span>
                        <strong>{item.prediction}</strong>
                      </div>

                      <div className="stat-item">
                        <span>AI score</span>
                        <strong>
                          {item.ai_likelihood ?? "N/A"}%
                        </strong>
                      </div>

                      <div className="stat-item">
                        <span>Human score</span>
                        <strong>
                          {item.human_likelihood ?? "N/A"}%
                        </strong>
                      </div>

                      <p
                        style={{
                          textAlign: "left",
                          maxWidth: "none",
                        }}
                      >
                        {item.explanation}
                      </p>
                    </div>
                  ))}
                </div>

                {result.errors?.length > 0 && (
                  <div
                    className="notice"
                    style={{ width: "100%" }}
                  >
                    <strong>Files not analyzed:</strong>

                    {result.errors.map((error, index) => (
                      <p key={index}>{error}</p>
                    ))}
                  </div>
                )}
                {result.results.length > 0 && (() => {
  const total = result.results.length;

  const avgAI = result.results.reduce(
    (sum, item) => sum + Number(item.ai_likelihood || 0),
    0
  ) / total;

  const avgHuman = result.results.reduce(
    (sum, item) => sum + Number(item.human_likelihood || 0),
    0
  ) / total;

  const overallPrediction =
    avgAI > avgHuman
      ? "AI-generated"
      : avgHuman > avgAI
      ? "Human-written"
      : "Mixed";

  return (
    <div style={{
      marginTop: "25px",
      padding: "20px",
      border: "1px solid #7964d8",
      borderRadius: "12px",
      textAlign: "left"
    }}>
      <h3>Overall Project Analysis</h3>

      <p>Total files analyzed: {total}</p>

      <p>Average AI Score: {avgAI.toFixed(2)}%</p>

      <p>Average Human Score: {avgHuman.toFixed(2)}%</p>

      <h3>Overall Prediction: {overallPrediction}</h3>

      <p>
        Experimental average of file-level scores,
        not verified authorship.
      </p>
    </div>
  );
})()}
              </div>
            ) : (
              <div className="result-placeholder">
                <div className="result-graphic">
                  <div className="graphic-circle">AI</div>
                </div>

                <h3>Ready for Analysis</h3>

                <p>
                  Submit source code or upload a project
                  to begin.
                </p>
              </div>
            )}
          </aside>
        </section>

        <footer className="footer">
          AI Code Detector · Intelligent Source Code Analysis

          <p style={{ marginTop: "8px" }}>
            Experimental classifier scores are not verified
            authorship probabilities.
          </p>
        </footer>
      </main>
    </div>
  );
}

export default App;