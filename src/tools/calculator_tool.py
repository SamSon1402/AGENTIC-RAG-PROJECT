"""Calculator tool for mathematical operations"""
from langchain.tools import BaseTool
import numexpr


class CalculatorTool(BaseTool):
    name: str = "calculator"
    description: str = """
    Perform mathematical calculations and data analysis.
    Use this when you need to:
    - Calculate percentages, ratios, or growth rates
    - Perform ROI or financial calculations
    - Compute averages, totals, or other statistics
    - Do mathematical operations on data
    
    Input should be a mathematical expression or calculation description.
    Supports: +, -, *, /, **, sqrt(), etc.
    
    Examples:
    - "100 * 1.15" (15% increase)
    - "sqrt(144)" (square root)
    - "(500000 - 450000) / 450000 * 100" (percentage change)
    
    Returns: Calculation result.
    """
    
    def _run(self, expression: str) -> str:
        """Perform calculation"""
        try:
            # Clean the expression
            expression = expression.strip()
            
            # Evaluate using numexpr (safer than eval)
            result = numexpr.evaluate(expression).item()
            
            return f"Calculation: {expression}\nResult: {result}"
        
        except Exception as e:
            return f"Calculation error: {str(e)}\nPlease provide a valid mathematical expression."
    
    async def _arun(self, expression: str) -> str:
        """Async version"""
        return self._run(expression)