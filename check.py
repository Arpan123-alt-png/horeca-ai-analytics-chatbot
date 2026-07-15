from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
import pandas as pd
import re

class HorecaAnalyst:
    def __init__(self, csv_path="horecadata.csv"):
        """Initialize the analysis system with direct CSV access"""
        try:
            # Load CSV data directly
            self.df = pd.read_csv(csv_path)
            print(f"✅ Successfully loaded {len(self.df)} records")
            
            # Initialize LLM
            self.llm = OllamaLLM(model="llama3.2")
            print("✅ LLM initialized with llama3.2")
            
            # Generate comprehensive schema description
            self.schema = self._generate_schema_description()
            print("\n📊 Data Schema:")
            print(self.schema)
            
        except Exception as e:
            raise Exception(f"❌ Initialization failed: {str(e)}")

    def _generate_schema_description(self):
        """Create detailed schema description for LLM"""
        schema_info = []
        for col in self.df.columns:
            dtype = str(self.df[col].dtype)
            sample = str(self.df[col].iloc[0]) if len(self.df) > 0 else "N/A"
            unique_count = self.df[col].nunique()
            schema_info.append(
                f"• {col}: {dtype} | {unique_count} unique values | Sample: {sample}"
            )
        return "\n".join(schema_info)

    def _generate_pandas_code(self, question):
        """Convert natural language to pandas code"""
        prompt = ChatPromptTemplate.from_template("""
        You are a data analyst working with a pandas DataFrame called 'df' containing HORECA outlet data.

        DATA SCHEMA:
        {schema}

        TASK: Convert this business question to Python/pandas code:
        QUESTION: {question}

        REQUIREMENTS:
        1. Return ONLY the executable Python code
        2. Store results in a variable called 'result'
        3. Handle potential missing data
        4. Include comments explaining key steps

        CODE:
        ```python
        # Your code here
        ```
        """)

        chain = prompt | self.llm
        response = chain.invoke({
            "schema": self.schema,
            "question": question
        })

        # Try to extract code from markdown block
        code_match = re.search(r'```python\n(.*?)\n```', response, re.DOTALL)
        code = code_match.group(1).strip() if code_match else response.strip()

        # Ensure the code contains assignment to 'result'
        if 'result' not in code or not re.search(r'\bresult\s*=', code):
            raise ValueError(
                f"Generated code does not assign any variable to 'result'.\nLLM Output:\n{response}"
            )

        return code
