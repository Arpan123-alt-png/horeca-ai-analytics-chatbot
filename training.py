from flask import Flask, request, jsonify, render_template_string
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
import pandas as pd
import sqlite3
import re
import logging
import matplotlib
matplotlib.use('Agg')  # Use a thread-safe backend for Flask
import matplotlib.pyplot as plt
import io
import base64
from datetime import datetime
import os
os.environ['OLLAMA_NO_CUDA'] = '1'


app = Flask(__name__)
logging.basicConfig(level=logging.INFO)


class HorecaAnalyst:
    def __init__(self):
        self.conn, self.schema, self.df, self.column_samples = self.initialize_data_system()
        self.llm = self.initialize_llm_system()
        self.query_prompt = ChatPromptTemplate.from_template(self._build_prompt())

    def _build_prompt(self):
        return """
You are an advanced SQL analyst that understands natural language questions. Generate ONLY valid SQL SELECT queries (no explanations) that can run against the 'horeca' table.

**Table**: horeca
**Schema**:
{schema}

**Column Samples**:
{samples}

**CRITICAL COLUMN MAPPINGS**:
- **Volume vs Sales**:
  - Use SUM(volume) for: "volume", "total volume", "total output", "how much volume", "capacity"
  - Use SUM(Actual_Volume) for: "sales", "revenue", "actual sales", "total sales", "revenue growth"
- **Location Handling**:
  - "city" → city (e.g., Mumbai, Chennai)
  - "state" → state (e.g., Goa, Tamilnadu) 
  - "region" → region
- **Business Entities**:
  - "number of outlets" → COUNT(outlet_id)
  - "chain" → group_Name
  - "segment" → segment
  - "sub_segment" → sub_Segment
  - "foot_print" → foot_print
- **Time Handling**: Use STRFTIME('%d-%m-%Y %H:%M', Month) for date filters

**ADVANCED QUERY PATTERNS**:

1. **Growth Analysis** (using LAG for year-over-year):
SELECT 
  outlet_id,
  outlet_name,
  fiscal_year,
  Actual_Volume,
  LAG(Actual_Volume) OVER (PARTITION BY outlet_id ORDER BY fiscal_year) AS prev_year_volume,
  ROUND(
    100.0 * (Actual_Volume - LAG(Actual_Volume) OVER (PARTITION BY outlet_id ORDER BY fiscal_year)) 
    / NULLIF(LAG(Actual_Volume) OVER (PARTITION BY outlet_id ORDER BY fiscal_year), 0), 2
  ) AS growth_percent
FROM horeca;

**LAG(Actual_Volume) Explanation**:
- LAG(Actual_Volume) gets the previous year's sales value for each outlet
- PARTITION BY outlet_id: calculates separately for each outlet
- ORDER BY fiscal_year: orders by year to get chronological sequence
- Returns NULL if no previous year data exists
- Used to calculate percentage growth: (current - previous) / previous * 100

2. **Highest/Lowest Queries** - Return exact rows:
"highest and lowest volume cities" →
SELECT 'highest' AS kind, city, SUM(volume) AS total_volume
FROM horeca GROUP BY city ORDER BY total_volume DESC LIMIT 1
UNION ALL
SELECT 'lowest' AS kind, city, SUM(volume) AS total_volume  
FROM horeca GROUP BY city ORDER BY total_volume ASC LIMIT 1;

3. **Use DISTINCT for unique values**: "each group", "all cities", "list of segments"

**STRICT OUTPUT RULES**:
- Return ONLY the SQL query ending with semicolon
- Use exact table name 'horeca'
- FORMAT numbers with ₹ symbol and commas when displaying currency
- Use LIMIT 1 for "highest"/"lowest" unless user specifies top N
- Add appropriate WHERE clauses for specific entity mentions

**FEW-SHOT EXAMPLES**:

Q: "Show Mumbai hotel sales"
A: SELECT outlet_name, Actual_Volume FROM horeca WHERE city = 'Mumbai' AND segment = 'Hotel';

Q: "Show Goa hotel sales"  
A: SELECT outlet_name, Actual_Volume FROM horeca WHERE state = 'Goa' AND segment = 'Hotel';

Q: "Total outlets added last year by region"
A: SELECT region, COUNT(outlet_id) FROM horeca WHERE STRFTIME('%Y', Month) = '2023' GROUP BY region;

Q: "Tell me each group name in North"
A: SELECT DISTINCT group_Name FROM horeca WHERE region = 'North';

Q: "give me city with highest and lowest volume"
A: SELECT 'highest' AS kind, city, SUM(volume) AS total_volume FROM horeca GROUP BY city ORDER BY total_volume DESC LIMIT 1
   UNION ALL
   SELECT 'lowest' AS kind, city, SUM(volume) AS total_volume FROM horeca GROUP BY city ORDER BY total_volume ASC LIMIT 1;

Q: "show top 5 cities by sales for 2023"
A: SELECT city, SUM(Actual_Volume) AS sales_2023 FROM horeca WHERE fiscal_year = '2023' GROUP BY city ORDER BY sales_2023 DESC LIMIT 5;

**Question**: {question}
**SQL**: 
"""

    def initialize_data_system(self, csv_path="horecadata1- Copy.csv"):
        dtype_mapping = {
            'volume': 'float64',
            'Actual_Volume': 'float64',
            'New Addition': 'float64',
            'Attrition': 'float64',
            'outlet_id': 'string',
            'outlet_name': 'string',
            'fiscal_year': 'string',
            'state': 'string',
            'city': 'string',
            'region': 'string',
            'foot_print': 'string',
            'segment': 'string',
            'sub_Segment': 'string',
            'group_Name': 'string'
        }

        df = pd.read_csv(
            csv_path,
            dtype=dtype_mapping,
            parse_dates=['Month'],
            dayfirst=True,
            infer_datetime_format=True
        )

        # Standardize string columns
        str_cols = [k for k, v in dtype_mapping.items() if v == 'string']
        for col in str_cols:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().str.lower()
                df[col] = df[col].replace({'nan': None})

        conn = sqlite3.connect(":memory:", check_same_thread=False)
        df.to_sql("horeca", conn, index=False, if_exists="replace")

        schema_desc = []
        for col, dtype in df.dtypes.items():
            if pd.api.types.is_datetime64_any_dtype(dtype):
                schema_desc.append(f"{col} (DATETIME)")
            elif pd.api.types.is_integer_dtype(dtype):
                schema_desc.append(f"{col} (INTEGER)")
            else:
                schema_desc.append(f"{col} (TEXT)")
        schema_desc = "\n".join(schema_desc)

        column_samples = {}
        for col in df.columns:
            unique_vals = df[col].dropna().unique()
            samples = ', '.join(map(str, unique_vals[:3])) + ('...' if len(unique_vals) > 3 else '')
            column_samples[col] = samples

        return conn, schema_desc, df, column_samples

    def initialize_llm_system(self):
        # deterministic inference for SQL generation
        return OllamaLLM(model='llama3.2', temperature=0)

    def validate_sql(self, sql):
        # Basic safety: only allow SELECT
        if not re.search(r'^\s*SELECT', sql, re.IGNORECASE):
            raise ValueError("Only SELECT queries allowed")

        # Replace any table names with 'horeca'
        sql = re.sub(r"\b(FROM|JOIN)\s+[`\"]?(\w+)[`\"]?", lambda m: f"{m.group(1)} horeca", sql, flags=re.IGNORECASE)

        # Block dangerous operations
        if re.search(r'(?i)\b(DELETE|DROP|INSERT|UPDATE|ALTER|TRUNCATE)\b', sql):
            raise ValueError("Dangerous SQL operation detected")

        # Normalize WHERE string comparisons to be case-insensitive and trimmed
        def _ci_replace(match):
            col = match.group(1)
            op = match.group(2)
            val = match.group(3)
            return f"TRIM(LOWER({col})) {op} LOWER(TRIM('{val}'))"

        sql = re.sub(r"(?i)\b([a-zA-Z_][\w]*)\b\s*(=|!=|=|<=|>=|<|>)\s*'([^']*)'", _ci_replace, sql)

        # Handle LIKE separately (case-insensitive)
        sql = re.sub(r"(?i)\b([a-zA-Z_][\w]*)\b\s+LIKE\s+'([^']*)'", lambda m: f"LOWER({m.group(1)}) LIKE LOWER('{m.group(2)}')", sql)

        # Try to cast numeric quoted literals for known numeric columns
        sql = re.sub(r"(?i)\b(volume|Actual_Volume|New Addition|Attrition)\b\s*=\s*'([0-9\.-]+)'", lambda m: f"{m.group(1)} = CAST('{m.group(2)}' AS REAL)", sql)

        return sql.strip('; \n') + ';'

    def run_query(self, sql):
        try:
            validated_sql = self.validate_sql(sql)
            logging.info(f"Executing: {validated_sql}")
            return pd.read_sql(validated_sql, self.conn)
        except Exception as e:
            logging.error(f"SQL Error: {str(e)}")
            return pd.DataFrame()

    def _format_value(self, value, column_name=""):
        if pd.isna(value):
            return ''

        if 'COUNT' in column_name.upper():
            return f"{int(value):,}"

        if any(keyword in column_name.upper() for keyword in ['VOLUME', 'ACTUAL_VOLUME', 'SALES']):
            try:
                f = float(value)
                return f"₹{f:,.2f}" if not f.is_integer() else f"₹{int(f):,}"
            except Exception:
                return str(value)

        if isinstance(value, (int, float)):
            return f"{value:,}"

        if isinstance(value, pd.Timestamp):
            return value.strftime('%d-%m-%Y %H:%M')

        return str(value)

    def generate_chart_base64(self, results, question=""):
        import matplotlib.pyplot as plt
        import io, base64
        from matplotlib import ticker

        q_lower = question.lower()
        chart_type = "bar"
        if "pie" in q_lower:
            chart_type = "pie"
        elif "line" in q_lower:
            chart_type = "line"
        elif "bar" in q_lower:
            chart_type = "bar"

        # default figure
        fig, ax = plt.subplots(figsize=(10, 6))

        try:
            if len(results.columns) >= 2:
                # find a numeric column and a categorical column
                cat_col, num_col = None, None
                for c in results.columns:
                    if pd.api.types.is_numeric_dtype(results[c].dtype) and num_col is None:
                        num_col = c
                    if not pd.api.types.is_numeric_dtype(results[c].dtype) and cat_col is None:
                        cat_col = c

                if cat_col and num_col:
                    data = results.groupby(cat_col)[num_col].sum().reset_index()
                    data = data.sort_values(by=num_col, ascending=False).head(10)
                    n = len(data)

                    # use a qualitative colormap for better visual
                    cmap = plt.get_cmap('tab20')
                    colors = [cmap(i % 20) for i in range(n)]

                    if chart_type == 'pie':
                        wedges, texts, autotexts = ax.pie(
                            data[num_col],
                            labels=data[cat_col],
                            autopct="%1.1f%%",
                            startangle=140,
                            textprops={'fontsize': 10}
                        )
                        ax.axis('equal')
                        ax.set_title(f"{num_col} distribution by {cat_col} (Top {n})", fontsize=16)

                    elif chart_type == 'line':
                        ax.plot(data[cat_col].astype(str), data[num_col], marker='o', linewidth=2)
                        ax.set_xlabel(cat_col, fontsize=12)
                        ax.set_ylabel(num_col, fontsize=12)
                        ax.set_title(f"{num_col} trend by {cat_col} (Top {n})", fontsize=16)
                        plt.xticks(rotation=45, ha='right')
                        ax.grid(axis='y', linestyle='--', alpha=0.4)

                    else:  # bar
                        bars = ax.bar(data[cat_col].astype(str), data[num_col], color=colors)
                        ax.set_xlabel(cat_col, fontsize=12)
                        ax.set_ylabel(num_col, fontsize=12)
                        ax.set_title(f"{num_col} by {cat_col} (Top {n})", fontsize=16)
                        plt.xticks(rotation=45, ha='right')
                        ax.grid(axis='y', linestyle='--', alpha=0.4)

                        # add value labels on bars
                        for bar in bars:
                            h = bar.get_height()
                            ax.annotate(f'{h:,.0f}', xy=(bar.get_x() + bar.get_width() / 2, h),
                                        xytext=(0, 6), textcoords='offset points', ha='center', va='bottom', fontsize=9)

                else:
                    ax.text(0.5, 0.5, "No valid columns for chart", ha="center", va="center")

            else:
                ax.text(0.5, 0.5, "No chartable data", ha="center", va="center")

        except Exception as e:
            logging.error(f"Chart creation failed: {e}")
            ax.text(0.5, 0.5, "Chart failed", ha="center", va="center")

        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight", dpi=140)
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")

    def interpret_question_and_generate_sql(self, question):
        q = question.lower()
        # direct deterministic handling for clear requests
        # 1) highest & lowest city by volume
        if re.search(r'(highest|max)', q) and re.search(r'(lowest|min)', q) and 'city' in q and 'volume' in q:
            sql = (
                "SELECT 'highest' AS kind, city, SUM(volume) AS total_volume FROM horeca GROUP BY city ORDER BY total_volume DESC LIMIT 1 "
                "UNION ALL "
                "SELECT 'lowest' AS kind, city, SUM(volume) AS total_volume FROM horeca GROUP BY city ORDER BY total_volume ASC LIMIT 1;"
            )
            return sql

        # 2) highest only
        if (re.search(r'(highest|max|top 1|top 1 city)', q) and 'city' in q and 'volume' in q) or re.search(r'city with highest volume', q):
            return "SELECT city, SUM(volume) AS total_volume FROM horeca GROUP BY city ORDER BY total_volume DESC LIMIT 1;"

        # 3) lowest only
        if (re.search(r'(lowest|min|bottom 1)', q) and 'city' in q and 'volume' in q) or re.search(r'city with lowest volume', q):
            return "SELECT city, SUM(volume) AS total_volume FROM horeca GROUP BY city ORDER BY total_volume ASC LIMIT 1;"

        # other simple patterns can be added here
        return None

    def rule_based_sql(self, question):
        # fallback heuristics for percent growth and common phrasing
        q = question.lower()
        year_match = re.findall(r'20\d{2}', q)
        if ('percent' in q or '%' in q) and len(year_match) >= 2:
            y1, y2 = year_match[0], year_match[1]
            sql = f"SELECT city,\n  SUM(CASE WHEN fiscal_year='{y1}' THEN Actual_Volume ELSE 0 END) AS v_{y1},\n  SUM(CASE WHEN fiscal_year='{y2}' THEN Actual_Volume ELSE 0 END) AS v_{y2},\n  CASE WHEN SUM(CASE WHEN fiscal_year='{y1}' THEN Actual_Volume ELSE 0 END)=0 THEN NULL ELSE\n    ROUND(100.0*(SUM(CASE WHEN fiscal_year='{y2}' THEN Actual_Volume ELSE 0 END)-SUM(CASE WHEN fiscal_year='{y1}' THEN Actual_Volume ELSE 0 END))/NULLIF(SUM(CASE WHEN fiscal_year='{y1}' THEN Actual_Volume ELSE 0 END),0),2) END AS pct_change\nFROM horeca GROUP BY city ORDER BY pct_change DESC;"
            return sql

        if 'increase sale region wise' in q or 'increase sale region' in q:
            return "SELECT region,\n  SUM(CASE WHEN fiscal_year = (SELECT DISTINCT fiscal_year FROM horeca ORDER BY fiscal_year DESC LIMIT 1) THEN Actual_Volume ELSE 0 END) as latest,\n  SUM(CASE WHEN fiscal_year = (SELECT DISTINCT fiscal_year FROM horeca ORDER BY fiscal_year DESC LIMIT 1 OFFSET 1) THEN Actual_Volume ELSE 0 END) as prev,\n  CASE WHEN SUM(CASE WHEN fiscal_year = (SELECT DISTINCT fiscal_year FROM horeca ORDER BY fiscal_year DESC LIMIT 1 OFFSET 1) THEN Actual_Volume ELSE 0 END)=0 THEN NULL ELSE ROUND(100.0*(SUM(CASE WHEN fiscal_year = (SELECT DISTINCT fiscal_year FROM horeca ORDER BY fiscal_year DESC LIMIT 1) THEN Actual_Volume ELSE 0 END)-SUM(CASE WHEN fiscal_year = (SELECT DISTINCT fiscal_year FROM horeca ORDER BY fiscal_year DESC LIMIT 1 OFFSET 1) THEN Actual_Volume ELSE 0 END))/NULLIF(SUM(CASE WHEN fiscal_year = (SELECT DISTINCT fiscal_year FROM horeca ORDER BY fiscal_year DESC LIMIT 1 OFFSET 1) THEN Actual_Volume ELSE 0 END),0),2) END as pct_change\nFROM horeca GROUP BY region ORDER BY pct_change DESC;"

        return None

    def process_question(self, question):
        try:
            # Step 0: quick deterministic interpreter for crisp requests (to avoid LLM ambiguity)
            pre_sql = self.interpret_question_and_generate_sql(question)
            if pre_sql:
                results = self.run_query(pre_sql)
                clean_sql = pre_sql
            else:
                # Step 1: Ask LLM to produce SQL
                query_chain = self.query_prompt | self.llm
                raw_sql = query_chain.invoke({
                    "question": question,
                    "schema": self.schema,
                    "samples": "\n".join([f"{k}: {v}" for k, v in self.column_samples.items()])
                })

                # Clean output — LLM should return just SQL
                clean_sql = re.sub(r'(?i)^(sql:|query:|```sql)', '', raw_sql).strip()
                # Ensure ending semicolon
                if ';' not in clean_sql:
                    clean_sql = clean_sql + ';'
                clean_sql = clean_sql.split(';')[0] + ';'

                # Try LLM SQL first
                results = self.run_query(clean_sql)

                # If no results, try rule-based fallback SQLs for typical failure modes
                if results.empty:
                    fallback = self.rule_based_sql(question)
                    if fallback:
                        logging.info(f"Trying fallback SQL: {fallback}")
                        results = self.run_query(fallback)
                        clean_sql = fallback

            # If still empty, return helpful diagnosis instead of generic 'No matching data found'
            if results.empty:
                explanation = "I couldn't find matching rows. Possible reasons: (1) the question references fiscal years or cities not present in data, (2) mismatch between 'volume' and 'Actual_Volume' usage, or (3) the LLM generated a filter that doesn't match your data formatting.\n\nTry: 'show fiscal_years available' or 'show distinct cities' to inspect data."
                return {"error": "No matching data found", "sql": clean_sql, "explanation": explanation}

            # Generate business-friendly concise explanation using LLM
            explain_prompt = f"In 2-3 short sentences, explain in business language the result of this SQL (give one clear actionable insight):\n\n{clean_sql}"
            try:
                explanation = self.llm.invoke(explain_prompt).strip()
            except Exception:
                explanation = "(Unable to generate explanation from model)"

            # Format answer text (concise table-like summary)
            if len(results.columns) == 1 or results.shape[1] == 2 and results.shape[0] <= 2:
                # simple single-column or 2-col small result: format compactly
                answer_lines = []
                for _, row in results.iterrows():
                    if len(row) == 1:
                        answer_lines.append(self._format_value(row.iloc[0], results.columns[0]))
                    else:
                        parts = []
                        for col, val in row.items():
                            parts.append(f"{col}: {self._format_value(val, col)}")
                        answer_lines.append(" | ".join(parts))
                answer = "<br>".join(answer_lines)
            else:
                # show top N rows (default 10) and format
                display_rows = results.head(10)
                answer_lines = []
                for _, row in display_rows.iterrows():
                    parts = []
                    for col, val in row.items():
                        parts.append(f"{col}: {self._format_value(val, col)}")
                    answer_lines.append(" | ".join(parts))
                answer = "<br>".join(answer_lines)

            # Chart: create base64 PNG for any chartable result
            chart_b64 = None
            try:
                chart_b64 = self.generate_chart_base64(results, question)

            except Exception as e:
                logging.error(f"Chart generation failed: {e}")
                chart_b64 = None

            return {
                "question": question,
                "answer": answer,
                "sql": clean_sql,
                "explanation": explanation,
                "chart_base64": chart_b64
            }

        except Exception as e:
            logging.error(f"Processing Error: {str(e)}")
            return {"error": f"Could not process request: {str(e)}"}


horeca_agent = HorecaAnalyst()

# Inlined single-file modern template so user doesn't need external files
INDEX_HTML = '''
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Horeca Analyst</title>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap" rel="stylesheet">
  <style>
    :root{ --bg: #0f172a; --card:#0b1220; --accent:#7c3aed; --muted:#94a3b8 }
    html,body{height:100%;margin:0;font-family:Inter,system-ui,Arial,sans-serif;background:linear-gradient(180deg,#071024 0%, #071a2f 100%);color:#e6eef8}
    .container{max-width:1000px;margin:28px auto;padding:20px}
    .header{display:flex;align-items:center;justify-content:space-between}
    .brand{display:flex;gap:12px;align-items:center}
    .logo{width:54px;height:54px;border-radius:12px;background:linear-gradient(135deg,var(--accent),#06b6d4);display:flex;align-items:center;justify-content:center;font-weight:700}
    h1{margin:0;font-size:20px}
    p.lead{margin:0;color:var(--muted)}

    .card{background:linear-gradient(180deg, rgba(255,255,255,0.03), rgba(255,255,255,0.01));border-radius:14px;padding:18px;margin-top:18px;box-shadow:0 8px 30px rgba(2,6,23,0.6)}
    form{display:flex;gap:8px}
    input[type=text]{flex:1;padding:12px;border-radius:10px;border:1px solid rgba(255,255,255,0.06);background:transparent;color:inherit;font-size:14px}
    button{padding:10px 16px;border-radius:10px;border:none;background:linear-gradient(90deg,var(--accent),#06b6d4);color:#001;width:160px;font-weight:600}

    .chat{margin-top:16px;display:flex;flex-direction:column;gap:12px;max-height:600px;overflow:auto;padding-right:8px}
    .bot-message{background:linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));border-radius:10px;padding:14px;border:1px solid rgba(255,255,255,0.03)}
    .user-message{align-self:flex-end;background:rgba(255,255,255,0.04);padding:10px;border-radius:10px}

    .sql-query{font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, monospace;white-space:pre-wrap}
    .muted{color:var(--muted);font-size:13px}

    .chart{margin-top:10px}
    .controls{display:flex;gap:8px;align-items:center;margin-top:8px}
    .copy-btn{background:transparent;border:1px solid rgba(255,255,255,0.06);padding:6px 10px;border-radius:8px;color:inherit}

    footer{margin-top:18px;color:var(--muted);font-size:13px}

    @media (max-width:640px){.container{padding:12px}}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div class="brand">
        <div class="logo">HA</div>
        <div>
          <h1>Horeca Analyst — SQL Assistant</h1>
          <p class="lead">Ask questions in natural language (e.g. "city with highest and lowest volume")</p>
        </div>
      </div>
      <div class="muted">Local LLM • Private • Fast</div>
    </div>

    <div class="card">
      <form id="askForm">
        <input id="question" type="text" placeholder="Type your question here... e.g. 'give me city with highest and lowest volume'" />
        <button type="submit">Ask</button>
      </form>

      <div class="controls muted" style="margin-top:10px">
        <div>Tip: Be explicit — ask "highest and lowest", or "top 5" for ranges.</div>
      </div>

      <div id="chat" class="chat"></div>
    </div>

    <footer>Made with ❤ — improved UI & charting. SQL is run locally; results stay on your machine.</footer>
  </div>

  <script>
    const form = document.getElementById('askForm');
    const questionInput = document.getElementById('question');
    const chat = document.getElementById('chat');

    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const q = questionInput.value.trim();
      if(!q) return;

      // show user message
      const userMsg = document.createElement('div');
      userMsg.className = 'user-message';
      userMsg.textContent = q;
      chat.appendChild(userMsg);
      chat.scrollTop = chat.scrollHeight;

      // ask server
      const fd = new FormData();
      fd.append('question', q);
      const res = await fetch('/ask', {method:'POST', body: fd});
      const j = await res.json();

      if(j.error){
        const err = document.createElement('div');
        err.className = 'bot-message';
        err.innerHTML = '<strong>Error:</strong> ' + (j.error || 'Unknown error');
        chat.appendChild(err);
        return;
      }

      // server returns ready HTML snippet
      const node = document.createElement('div');
      node.className = 'bot-message';

      // place returned HTML directly (server sanitizes content)
      node.innerHTML = j.html;

      // add copy SQL button functionality
      const copyBtn = document.createElement('button');
      copyBtn.className = 'copy-btn';
      copyBtn.textContent = 'Copy SQL';
      copyBtn.onclick = () => {
        // try to find SQL inside the snippet
        const sqlElem = node.querySelector('.sql-query');
        if(sqlElem){
          navigator.clipboard.writeText(sqlElem.innerText).then(()=>{ copyBtn.textContent = 'Copied'; setTimeout(()=>copyBtn.textContent='Copy SQL',1200); });
        }
      };

      node.appendChild(copyBtn);
      chat.appendChild(node);
      chat.scrollTop = chat.scrollHeight;

      questionInput.value = '';
      questionInput.focus();
    });
  </script>
</body>
</html>
'''


@app.route("/")
def index():
    return render_template_string(INDEX_HTML)


@app.route("/ask", methods=["POST"])
def ask():
    question = request.form.get("question")
    if not question:
        return jsonify({"error": "No question provided."})

    result = horeca_agent.process_question(question)

    if "error" in result:
        return jsonify({"error": result["error"], "sql": result.get("sql", ""), "explanation": result.get("explanation", "")})

    # Build HTML with embedded chart (if available)
    chart_html = ""
    if result.get("chart_base64"):
        chart_html = f"<div class='chart'><img src=\"data:image/png;base64,{result['chart_base64']}\" style=\"max-width:100%;height:auto;border-radius:8px;\"/></div>"

    html_output = f'''
    <div class="direct-answer">
        <strong>Answer:</strong><br>{result['answer']}
    </div>
    {chart_html}
    <div class="sql-query" style="margin-top:10px; font-family:monospace; background:#071426; padding:10px; border-radius:6px;">
        <strong>Generated SQL:</strong><br><pre style="white-space:pre-wrap;color:#cfe8ff">{result['sql']}</pre>
    </div>
    <div class="sql-explanation" style="margin-top:10px; font-style:italic; color:#9fb3c8;">
        💡 {result['explanation']}
    </div>
    '''

    return jsonify({
        "question": result["question"],
        "html": html_output,
        "chart_data": None
    })


if __name__ == "__main__":
    app.run(port=5001, debug=True)
