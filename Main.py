from flask import Flask, request, jsonify, render_template
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
import pandas as pd
import sqlite3
import re
import logging

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

class HorecaAnalyst:
    def __init__(self):
        self.conn, self.schema, self.df, self.column_samples = self.initialize_data_system()
        self.llm = self.initialize_llm_system()
        self.query_prompt = ChatPromptTemplate.from_template("""
        You are an advanced SQL analyst that understands natural language questions. Generate SQL for this question based on the HORECA database schema:

        **Table**: horeca
        **Schema**:
        {schema}
        
        **Column Samples**:
        {samples}

        **Column Mappings**:
        - Location-related: city, state, region
        - Numbers/Quantities: volume, Actual_Volume
        - Time: Month (format as "%d-%m-%Y %H:%M")
        - Business Info: outlet_name, group_Name, segment
        - Operations: New Addition, Attrition
        - Categories: foot_print, sub_Segment
        **Location Examples**:
        - Goa → state
        - Mumbai → city
        - Tamilnadu → state
        - Chennai → city
        
        **Guidelines**:

1. FIRST analyze question for intent and match precise keywords.
2.  Use **volume** (not Actual_Volume) for any question that includes:
   - "volume", "total volume", "total output", or "how much volume"
   → Always use: SUM(volume)
 Use **Actual_Volume** ONLY when the question includes:
   - "sales", "revenue", "actual sales", "total sales"
   → Use: SUM(Actual_Volume)
   - Do NOT confuse "total volume" with "sales"
   - "city"→ city
   - "state"→ state
   - "region"→ region
   - "number of outlets" → COUNT(outlet_id)
   - "growth" → SELECT
  outlet_id,
  outlet_name,
  fiscal_year,
  Actual_Volume,
  LAG(Actual_Volume) OVER (PARTITION BY outlet_id ORDER BY fiscal_year) AS prev_year_volume,
  ROUND(
    100.0 * (Actual_Volume - LAG(Actual_Volume) OVER (PARTITION BY outlet_id ORDER BY fiscal_year)) 
    / NULLIF(LAG(Actual_Volume) OVER (PARTITION BY outlet_id ORDER BY fiscal_year), 0), 2
  ) AS growth_percent
 FROM csv_path;
what is LAG(Actual Volume) here explain each and everything in detail in this code
   
   - "chain" → group_Name
   - "segment" → segment
   - "sub_Segment" → sub_Segment
   - "foot_print" → foot_print
   
3. Handle date filters using STRFTIME("%d-%m-%Y %H:%M", Month)
4. Use APPROPRIATE AGGREGATES based on question intent
5. Use DISTINCT when the question asks for unique values (e.g., "each group", "all cities", "list of segments")
6. Add WHERE clauses for specific entity mentions
7. FORMAT numbers with ₹ symbol and commas

        **Examples**:
        Q: "Show Mumbai hotel sales"
        A: SELECT outlet_name, Actual_Volume FROM horeca WHERE city = 'Mumbai' AND segment = 'Hotel'
        
        Q: "Show Goa hotel sales"
        A: SELECT outlet_name, Actual_Volume FROM horeca WHERE state = 'Goa' AND segment = 'Hotel'
                                                             
        Q: "Total outlets added last year by region"
        A: SELECT region, COUNT(outlet_id) FROM horeca WHERE STRFTIME('%Y', Month) = '2023' GROUP BY region
                                                             
        Q: "Tell me each group name in North"
        A: SELECT DISTINCT group_Name FROM horeca WHERE region = 'North';

        **Question**: {question}
        **SQL**: 
        """)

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
            parse_dates=['Month']
        )

        int_cols = ['volume', 'Actual_Volume', 'New Addition', 'Attrition']
        

        str_cols = [k for k, v in dtype_mapping.items() if v == 'string']
        # Clean string columns - trim whitespace and standardize case
        for col in str_cols:
            df[col] = df[col].str.strip().str.lower()
            
        df[str_cols] = df[str_cols].astype('string')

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
        # Ensure only SELECT queries
        if not re.search(r'^\s*SELECT', sql, re.IGNORECASE):
            raise ValueError("Only SELECT queries allowed")

        # Force table name to 'horeca' for FROM and JOIN clauses
        sql = re.sub(
            r'\b(?:FROM|JOIN)\s+(\w+)',
            lambda m: f"{m.group(0).split()[0]} horeca",
            sql,
            flags=re.IGNORECASE
        )

        # Block dangerous SQL operations
        if re.search(r'(?i)\b(DELETE|DROP|INSERT|UPDATE|ALTER|TRUNCATE)\b', sql):
            raise ValueError("Dangerous SQL operation detected")

        # Better case-insensitive and whitespace handling for string comparisons
        # First, identify WHERE clauses with string comparisons
        sql = re.sub(
            r"(?i)(WHERE\s+)(\w+)(\s*=\s*)'([^']*)'",
            lambda m: f"{m.group(1)}TRIM(LOWER({m.group(2)})){m.group(3)}LOWER(TRIM('{m.group(4)}'))",
            sql
        )
        
        # Handle LIKE clauses as well
        sql = re.sub(
            r"(?i)(WHERE\s+)(\w+)(\s+LIKE\s+)'([^']*)'",
            lambda m: f"{m.group(1)}LOWER({m.group(2)}){m.group(3)}LOWER('{m.group(4)}')",
            sql
        )
        
        # Handle AND/OR conditions
        sql = re.sub(
            r"(?i)(AND|OR)(\s+)(\w+)(\s*=\s*)'([^']*)'",
            lambda m: f"{m.group(1)}{m.group(2)}TRIM(LOWER({m.group(3)})){m.group(4)}LOWER(TRIM('{m.group(5)}'))",
            sql
        )

        # Fix numeric casting (e.g., volume = '100' → CAST('100' AS INTEGER))
        sql = re.sub(r"(?i)(WHERE\s+volume\s*=\s*)('[^']+')", r"\1CAST(\2 AS INTEGER)", sql)
        sql = re.sub(r"(?i)(WHERE\s+Actual_Volume\s*=\s*)('[^']+')", r"\1CAST(\2 AS INTEGER)", sql)

        # Clean up and return
        return sql.strip('; \n') + ';'

    def run_query(self, sql):
        try:
            validated_sql = self.validate_sql(sql)
            logging.info(f"Executing: {validated_sql}")
            return pd.read_sql(validated_sql, self.conn)
        except Exception as e:
            logging.error(f"SQL Error: {str(e)}")
            return pd.DataFrame()
            
    def process_question(self, question):
        try:
            query_chain = self.query_prompt | self.llm
            raw_sql = query_chain.invoke({
                "question": question,
                "schema": self.schema,
                "samples": "\n".join([f"{k}: {v}" for k, v in self.column_samples.items()])
            })

            clean_sql = re.sub(r'(?i)^\s*(sql|query|```sql|```)', '', raw_sql)
            clean_sql = clean_sql.split(';')[0] + ';'

            results = self.run_query(clean_sql)

            if results.empty:
                return {"error": "No matching data found"}

            if len(results.columns) == 1:
                column_name = results.columns[0]
                answer = "<br>".join([
                    self._format_value(val, column_name) for val in results.iloc[:, 0]
                ])
            else:
                answer = "<br>".join([
                    ", ".join([f"{col}: {self._format_value(val, col)}"
                              for col, val in row.items()])
                    for _, row in results.iterrows()
                ])

            return {"question": question, "answer": answer}
        except Exception as e:
            logging.error(f"Processing Error: {str(e)}")
            return {"error": f"Could not process request: {str(e)}"}

    def _format_value(self, value, column_name=""):
        # Handle counts (e.g., COUNT(outlet_id))
        if 'COUNT' in column_name.upper():
            return f"{value:,}"
        
        # Handle currency columns with proper decimal handling
        if any(keyword in column_name.upper() for keyword in ['VOLUME', 'ACTUAL_VOLUME', 'SALES']):
            if isinstance(value, float):
                # Show 2 decimal places for floats, none for integers
                return f"₹{value:,.2f}" if not value.is_integer() else f"₹{value:,.0f}"
            return f"₹{value:,.2f}"
        
        # Default numeric formatting
        if isinstance(value, (int, float)):
            return f"{value:,}"
        
        return str(value)


horeca_agent = HorecaAnalyst()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    question = request.form.get("question")
    if not question:
        return jsonify({"error": "No question provided."})

    result = horeca_agent.process_question(question)

    if "error" in result:
        return jsonify({"error": result["error"]})

    html_output = f"""
    <div class="bot-message">
        <div class="direct-answer">
            {result['answer']}
        </div>
    </div>
    """
    return jsonify({
        "question": result["question"],
        "html": html_output
    })

if __name__ == "__main__":
     app.run(port=5001)
    
