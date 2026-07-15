from flask import Flask, request, jsonify, render_template
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
import pandas as pd
import sqlite3
import re
import logging
import matplotlib
matplotlib.use('Agg')  # Use a thread-safe backend for Flask
import matplotlib.pyplot as plt

import matplotlib.pyplot as plt
import io
import base64
from datetime import datetime

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

class HorecaAnalyst:
    def __init__(self):
        self.conn, self.schema, self.df, self.column_samples = self.initialize_data_system()
        # Keep deterministic generation for SQL
        self.llm = self.initialize_llm_system()
        self.query_prompt = ChatPromptTemplate.from_template(self._build_prompt())

    def _build_prompt(self):
        # Stronger few-shot + explicit instructions to produce only SQL and nothing else
        return """
You are an advanced SQL analyst assistant. Only return a single valid SQL SELECT query (no explanation) that can run against the 'horeca' table and follows the rules below.

Rules:
- Use table name exactly 'horeca'.
- When the user asks about 'volume' use SUM(volume). When user asks about 'sales' or 'actual' use SUM(Actual_Volume).
- Use COUNT(outlet_id) for 'number of outlets'.
- Format dates using STRFTIME('%d-%m-%Y %H:%M', Month) when needed.
- For percent-growth style questions, prefer analytic functions (LAG) or a self-join when appropriate.
- Only return the SQL statement (end with a semicolon) and nothing else.

Schema:
{schema}

Column samples:
{samples}

Question: {question}

SQL:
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
        return OllamaLLM(model='mistral', temperature=0)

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
        # This handles multiple conditions as well (global substitution)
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

        # Choose chart type
        q_lower = question.lower()
        chart_type = "bar"
        if "pie" in q_lower:
            chart_type = "pie"
        elif "line" in q_lower:
            chart_type = "line"
        elif "bar" in q_lower:
            chart_type = "bar"

        if len(results.columns) >= 2:
            cat_col, num_col = None, None
            for c in results.columns:
                if pd.api.types.is_numeric_dtype(results[c].dtype) and num_col is None:
                    num_col = c
                if not pd.api.types.is_numeric_dtype(results[c].dtype) and cat_col is None:
                    cat_col = c

            if cat_col and num_col:
                data = results.groupby(cat_col)[num_col].sum().reset_index()

                # 🔹 Sort and keep top 10 for readability
                data = data.sort_values(by=num_col, ascending=False).head(10)

                n = len(data)
                # 🔹 Dynamic figure size
                width = max(8, n * 0.8)
                height = 6 if chart_type != "pie" else 8
                fig, ax = plt.subplots(figsize=(width, height))

                if chart_type == "pie":
                    wedges, texts, autotexts = ax.pie(
                        data[num_col],
                        labels=data[cat_col],
                        autopct="%1.1f%%",
                        startangle=90,
                        textprops={'fontsize': 9},
                        wedgeprops={'width': 0.4}
                    )
                    ax.set_title(f"{num_col} distribution by {cat_col} (Top 10)", fontsize=14)
                    ax.axis('equal')

                elif chart_type == "line":
                    ax.plot(data[cat_col].astype(str), data[num_col], marker='o', linewidth=2)
                    ax.set_xlabel(cat_col)
                    ax.set_ylabel(num_col)
                    ax.set_title(f"{num_col} trend by {cat_col} (Top 10)", fontsize=14)
                    plt.xticks(rotation=45, ha='right')

                else:  # bar
                    ax.bar(data[cat_col].astype(str), data[num_col], color='skyblue')
                    ax.set_xlabel(cat_col)
                    ax.set_ylabel(num_col)
                    ax.set_title(f"{num_col} by {cat_col} (Top 10)", fontsize=14)
                    plt.xticks(rotation=45, ha='right')

            else:
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.text(0.5, 0.5, "No valid columns for chart", ha="center", va="center")
        else:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.text(0.5, 0.5, "No chartable data", ha="center", va="center")

        buf = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")

    def rule_based_sql(self, question):
        # Simple heuristics for common failing cases like "percent increase from YEAR to YEAR"
        q = question.lower()
        year_match = re.findall(r'20\d{2}', q)
        if 'percent' in q or 'percent' in q or ' % ' in q:
            if len(year_match) >= 2:
                y1, y2 = year_match[0], year_match[1]
                # Build SQL that computes percent change of Actual_Volume by city between two fiscal years
                sql = f"SELECT city,\n" \
                      f"  SUM(CASE WHEN fiscal_year='{y1}' THEN Actual_Volume ELSE 0 END) AS v_{y1},\n" \
                      f"  SUM(CASE WHEN fiscal_year='{y2}' THEN Actual_Volume ELSE 0 END) AS v_{y2},\n" \
                      f"  CASE WHEN SUM(CASE WHEN fiscal_year='{y1}' THEN Actual_Volume ELSE 0 END)=0 THEN NULL ELSE\n" \
                      f"    ROUND(100.0*(SUM(CASE WHEN fiscal_year='{y2}' THEN Actual_Volume ELSE 0 END)-SUM(CASE WHEN fiscal_year='{y1}' THEN Actual_Volume ELSE 0 END))/NULLIF(SUM(CASE WHEN fiscal_year='{y1}' THEN Actual_Volume ELSE 0 END),0),2) END AS pct_change\n" \
                      f"FROM horeca GROUP BY city ORDER BY pct_change DESC;"
                return sql
        # Growth region wise for next year -> provide recent trend compute
        if 'increase sale region wise' in q or 'increase sale region' in q:
            # build a summary of growth percent last two years by region
            return "SELECT region,\n  SUM(CASE WHEN fiscal_year = (SELECT DISTINCT fiscal_year FROM horeca ORDER BY fiscal_year DESC LIMIT 1) THEN Actual_Volume ELSE 0 END) as latest,\n  SUM(CASE WHEN fiscal_year = (SELECT DISTINCT fiscal_year FROM horeca ORDER BY fiscal_year DESC LIMIT 1 OFFSET 1) THEN Actual_Volume ELSE 0 END) as prev,\n  CASE WHEN SUM(CASE WHEN fiscal_year = (SELECT DISTINCT fiscal_year FROM horeca ORDER BY fiscal_year DESC LIMIT 1 OFFSET 1) THEN Actual_Volume ELSE 0 END)=0 THEN NULL ELSE ROUND(100.0*(SUM(CASE WHEN fiscal_year = (SELECT DISTINCT fiscal_year FROM horeca ORDER BY fiscal_year DESC LIMIT 1) THEN Actual_Volume ELSE 0 END)-SUM(CASE WHEN fiscal_year = (SELECT DISTINCT fiscal_year FROM horeca ORDER BY fiscal_year DESC LIMIT 1 OFFSET 1) THEN Actual_Volume ELSE 0 END))/NULLIF(SUM(CASE WHEN fiscal_year = (SELECT DISTINCT fiscal_year FROM horeca ORDER BY fiscal_year DESC LIMIT 1 OFFSET 1) THEN Actual_Volume ELSE 0 END),0),2) END as pct_change\nFROM horeca GROUP BY region ORDER BY pct_change DESC;"

        return None

    def process_question(self, question):
        try:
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
                # Provide recommended checks and a compact human-friendly suggestion
                explanation = "I couldn't find matching rows. Possible reasons: (1) the question references fiscal years or cities not present in data, (2) mismatch between 'volume' and 'Actual_Volume' usage, or (3) the LLM generated a filter that doesn't match your data formatting.\n\nTry: 'show fiscal_years available' or 'show distinct cities' to inspect data."
                return {"error": "No matching data found", "sql": clean_sql, "explanation": explanation}

            # Generate business-friendly concise explanation using LLM
            explain_prompt = f"In 2-3 short sentences, explain in business language the result of this SQL (give one clear actionable insight):\n\n{clean_sql}"
            try:
                explanation = self.llm.invoke(explain_prompt).strip()
            except Exception:
                explanation = "(Unable to generate explanation from model)"

            # Format answer text (concise table-like summary)
            if len(results.columns) == 1:
                column_name = results.columns[0]
                answer = "<br>".join([self._format_value(val, column_name) for val in results.iloc[:, 0]])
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

@app.route("/")
def index():
    return render_template("index2.html")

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
        chart_html = f"<div style='margin-top:10px;'><img src=\"data:image/png;base64,{result['chart_base64']}\" style=\"max-width:100%;height:auto;\"/></div>"

    html_output = f"""
    <div class="bot-message">
        <div class="direct-answer">
            <strong>Answer:</strong><br>{result['answer']}
        </div>
        {chart_html}
        <div class="sql-query" style="margin-top:10px; font-family:monospace; background:#f7f7f7; padding:10px; border-radius:5px;">
            <strong>Generated SQL:</strong><br>{result['sql']}
        </div>
        <div class="sql-explanation" style="margin-top:10px; font-style:italic; color:#555;">
            💡 {result['explanation']}
        </div>
    </div>
    """

    return jsonify({
        "question": result["question"],
        "html": html_output,
        "chart_data": None
    })


if __name__ == "__main__":
    app.run(port=5001)