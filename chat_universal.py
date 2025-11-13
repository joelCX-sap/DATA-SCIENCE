import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import re
from dataclasses import dataclass, asdict

# Import existing modules
try:
    from chat import MaintenanceQuestionHandler, MaintenanceDataManager
    CHAT_MODULE_AVAILABLE = True
except ImportError:
    CHAT_MODULE_AVAILABLE = False

try:
    from chat_kpi import ChatKPIGenerator, ChartConfig
    CHAT_KPI_MODULE_AVAILABLE = True
except ImportError:
    CHAT_KPI_MODULE_AVAILABLE = False

# Import LLM functionality
try:
    from dotenv import load_dotenv
    load_dotenv()
    
    from gen_ai_hub.proxy.core.proxy_clients import get_proxy_client
    from gen_ai_hub.proxy.langchain.openai import ChatOpenAI
    
    proxy_client = get_proxy_client('gen-ai-hub')
    MODEL_NAME = "gpt-4.1"
    
    def ask_llm_universal(prompt: str) -> str:
        try:
            llm = ChatOpenAI(proxy_model_name=MODEL_NAME, proxy_client=proxy_client)
            result = llm.invoke(prompt)
            return result.content
        except Exception as e:
            st.error(f"⚠️ Error en llamada LLM: {e}")
            return None
            
except ImportError as e:
    def ask_llm_universal(prompt: str) -> str:
        # Fallback básico cuando no hay LLM disponible
        return f"Análisis básico para: {prompt}"

@dataclass
class UniversalResponse:
    intent: str  # 'chart', 'analysis', 'both', 'unknown'
    text_response: Optional[str] = None
    chart_config: Optional[Dict] = None
    confidence: float = 0.0
    reasoning: Optional[str] = None

class UniversalChatProcessor:
    def __init__(self):
        self.chat_handler = None
        self.kpi_generator = None
        self.data_manager = None
        
        # Inicializar módulos si están disponibles
        if CHAT_MODULE_AVAILABLE:
            self.data_manager = MaintenanceDataManager()
        
        if CHAT_KPI_MODULE_AVAILABLE:
            self.kpi_generator = ChatKPIGenerator()
    
    def initialize_with_data(self, df_maintenance: pd.DataFrame, df_equipments: pd.DataFrame = None):
        """Inicializar con datos de mantenimiento"""
        if CHAT_MODULE_AVAILABLE and self.data_manager:
            self.data_manager.load_data_from_session_state(df_maintenance, df_equipments)
            self.chat_handler = MaintenanceQuestionHandler(self.data_manager)
    
    def classify_user_intent(self, user_prompt: str) -> UniversalResponse:
        """Clasificar la intención del usuario usando LLM"""
        
        classification_prompt = f"""
        Eres un clasificador de intenciones para un sistema de análisis de datos de mantenimiento industrial.
        
        PROMPT DEL USUARIO: "{user_prompt}"
        
        Analiza el prompt y determina qué tipo de respuesta necesita el usuario:
        
        OPCIONES:
        1. "chart" - El usuario quiere un gráfico/visualización (palabras clave: gráfico, mostrar, visualizar, barras, pie, líneas, distribución, evolución, comparar)
        2. "analysis" - El usuario quiere análisis de texto/datos (palabras clave: cuántos, qué, cómo, por qué, análisis, explicar, detalles, información)
        3. "both" - El usuario quiere tanto gráfico como análisis (prompts generales como "quiero ver las órdenes", "mostrar mantenimiento", "analizar datos")
        4. "unknown" - No está claro qué quiere el usuario
        
        EJEMPLOS:
        - "crear un gráfico de barras" → chart
        - "cuántas órdenes hay cerradas" → analysis  
        - "quiero ver las órdenes" → both
        - "mostrar el mantenimiento" → both
        - "analizar los datos de equipos" → both
        - "hola" → unknown
        
        Responde ÚNICAMENTE en formato JSON:
        {{
            "intent": "chart|analysis|both|unknown",
            "confidence": 0.0-1.0,
            "reasoning": "breve explicación de por qué elegiste esta clasificación",
            "suggested_chart": "tipo de gráfico sugerido si aplica",
            "suggested_analysis": "tipo de análisis sugerido si aplica"
        }}
        """
        
        llm_response = ask_llm_universal(classification_prompt)
        
        if not llm_response:
            # Fallback: clasificación básica por palabras clave
            return self._basic_intent_classification(user_prompt)
        
        try:
            classification = json.loads(llm_response)
            
            return UniversalResponse(
                intent=classification.get('intent', 'unknown'),
                confidence=classification.get('confidence', 0.5),
                reasoning=classification.get('reasoning', 'Clasificación automática'),
                chart_config={
                    'suggested_chart': classification.get('suggested_chart'),
                    'suggested_analysis': classification.get('suggested_analysis')
                }
            )
            
        except json.JSONDecodeError:
            return self._basic_intent_classification(user_prompt)
    
    def _basic_intent_classification(self, user_prompt: str) -> UniversalResponse:
        """Clasificación básica por palabras clave cuando no hay LLM"""
        prompt_lower = user_prompt.lower()
        
        # Palabras clave para gráficos
        chart_keywords = ['gráfico', 'grafico', 'chart', 'barras', 'pie', 'torta', 'líneas', 'lineas', 
                         'visualizar', 'mostrar', 'distribución', 'distribucion', 'evolución', 'evolucion']
        
        # Palabras clave para análisis
        analysis_keywords = ['cuántos', 'cuantos', 'qué', 'que', 'cómo', 'como', 'por qué', 'porque', 
                           'análisis', 'analisis', 'explicar', 'detalles', 'información', 'informacion']
        
        # Palabras clave para ambos
        both_keywords = ['ver', 'mostrar', 'datos', 'órdenes', 'ordenes', 'mantenimiento', 'equipos']
        
        chart_score = sum(1 for keyword in chart_keywords if keyword in prompt_lower)
        analysis_score = sum(1 for keyword in analysis_keywords if keyword in prompt_lower)
        both_score = sum(1 for keyword in both_keywords if keyword in prompt_lower)
        
        if chart_score > analysis_score and chart_score > both_score:
            return UniversalResponse(intent='chart', confidence=0.7, reasoning='Palabras clave de gráficos detectadas')
        elif analysis_score > chart_score and analysis_score > both_score:
            return UniversalResponse(intent='analysis', confidence=0.7, reasoning='Palabras clave de análisis detectadas')
        elif both_score > 0 or (chart_score > 0 and analysis_score > 0):
            return UniversalResponse(intent='both', confidence=0.8, reasoning='Prompt general o mixto detectado')
        else:
            return UniversalResponse(intent='unknown', confidence=0.3, reasoning='No se detectaron patrones claros')
    
    def process_universal_request(self, user_prompt: str, df_maintenance: pd.DataFrame, 
                                df_equipments: pd.DataFrame = None) -> Dict[str, Any]:
        """Procesar solicitud universal del usuario"""
        
        # Clasificar intención
        intent_response = self.classify_user_intent(user_prompt)
        
        result = {
            'intent': intent_response.intent,
            'confidence': intent_response.confidence,
            'reasoning': intent_response.reasoning,
            'text_response': None,
            'chart_config': None,
            'chart_figure': None,
            'chart_data': None,
            'error': None
        }
        
        try:
            if intent_response.intent == 'analysis':
                # Solo análisis de texto
                result.update(self._generate_text_analysis(user_prompt))
                
            elif intent_response.intent == 'chart':
                # Solo gráfico
                result.update(self._generate_chart_only(user_prompt, df_maintenance))
                
            elif intent_response.intent == 'both':
                # Ambos: análisis + gráfico
                result.update(self._generate_both_responses(user_prompt, df_maintenance, df_equipments))
                
            else:
                # Intent desconocido
                result['error'] = "No pude entender tu solicitud. ¿Podrías ser más específico?"
                result['text_response'] = self._generate_help_response()
        
        except Exception as e:
            result['error'] = f"Error procesando solicitud: {str(e)}"
        
        return result
    
    def _generate_text_analysis(self, user_prompt: str) -> Dict[str, Any]:
        """Generar solo análisis de texto"""
        result = {}
        
        if self.chat_handler:
            result['text_response'] = self.chat_handler.answer_question(user_prompt)
        else:
            result['text_response'] = f"Análisis solicitado para: {user_prompt}\n\n(Módulo de chat no disponible)"
        
        return result
    
    def _generate_chart_only(self, user_prompt: str, df_maintenance: pd.DataFrame) -> Dict[str, Any]:
        """Generar solo gráfico"""
        result = {}
        
        if self.kpi_generator:
            chart_config = self.kpi_generator.generate_chart_config(user_prompt, df_maintenance)
            if chart_config:
                chart_data = self.kpi_generator.prepare_data_for_chart(df_maintenance, chart_config)
                chart_figure = self.kpi_generator.create_chart(chart_data, chart_config)
                
                result['chart_config'] = asdict(chart_config)
                result['chart_figure'] = chart_figure
                result['chart_data'] = chart_data
            else:
                result['error'] = "No pude generar el gráfico solicitado"
        else:
            result['error'] = "Módulo de gráficos no disponible"
        
        return result
    
    def _generate_both_responses(self, user_prompt: str, df_maintenance: pd.DataFrame, 
                               df_equipments: pd.DataFrame = None) -> Dict[str, Any]:
        """Generar tanto análisis como gráfico"""
        result = {}
        
        # Generar análisis de texto
        if self.chat_handler:
            # Crear un prompt más específico para el análisis
            analysis_prompt = f"Analiza los datos de mantenimiento relacionados con: {user_prompt}"
            result['text_response'] = self.chat_handler.answer_question(analysis_prompt)
        
        # Generar gráfico sugerido
        if self.kpi_generator:
            # Crear un prompt más específico para el gráfico
            chart_prompt = self._suggest_chart_for_general_request(user_prompt, df_maintenance)
            
            chart_config = self.kpi_generator.generate_chart_config(chart_prompt, df_maintenance)
            if chart_config:
                chart_data = self.kpi_generator.prepare_data_for_chart(df_maintenance, chart_config)
                chart_figure = self.kpi_generator.create_chart(chart_data, chart_config)
                
                result['chart_config'] = asdict(chart_config)
                result['chart_figure'] = chart_figure
                result['chart_data'] = chart_data
        
        # Si no se pudo generar ninguno, dar respuesta básica
        if not result.get('text_response') and not result.get('chart_figure'):
            result['text_response'] = self._generate_basic_summary(df_maintenance, df_equipments)
            result['error'] = "Módulos especializados no disponibles, mostrando resumen básico"
        
        return result
    
    def _suggest_chart_for_general_request(self, user_prompt: str, df_maintenance: pd.DataFrame) -> str:
        """Sugerir un gráfico apropiado para solicitudes generales"""
        prompt_lower = user_prompt.lower()
        
        if 'orden' in prompt_lower:
            if 'tiempo' in prompt_lower or 'evolución' in prompt_lower:
                return "Crear un gráfico de líneas de la evolución temporal de órdenes de mantenimiento"
            elif 'clase' in prompt_lower:
                return "Crear un gráfico de barras de órdenes por clase de orden"
            elif 'status' in prompt_lower or 'estado' in prompt_lower:
                return "Mostrar un gráfico de torta de órdenes por status del sistema"
            else:
                return "Crear un gráfico de barras de órdenes por clase de orden"
        
        elif 'equipo' in prompt_lower:
            return "Crear un gráfico de barras de órdenes por equipo"
        
        elif 'planificador' in prompt_lower:
            return "Crear un gráfico de barras de órdenes por grupo planificador"
        
        else:
            # Default: gráfico más común
            return "Crear un gráfico de barras de órdenes por clase de orden"
    
    def _generate_basic_summary(self, df_maintenance: pd.DataFrame, 
                              df_equipments: pd.DataFrame = None) -> str:
        """Generar resumen básico cuando no hay módulos especializados"""
        summary = f"""
        📊 **Resumen de Datos de Mantenimiento**
        
        **Órdenes de Mantenimiento:**
        - Total de órdenes: {len(df_maintenance):,}
        - Período de datos: {df_maintenance['fecha_entrada'].min().strftime('%Y-%m-%d') if 'fecha_entrada' in df_maintenance.columns else 'N/A'} a {df_maintenance['fecha_entrada'].max().strftime('%Y-%m-%d') if 'fecha_entrada' in df_maintenance.columns else 'N/A'}
        
        **Distribución por Status:**
        """
        
        if 'nombre_status_sistema' in df_maintenance.columns:
            status_counts = df_maintenance['nombre_status_sistema'].value_counts().head(5)
            for status, count in status_counts.items():
                summary += f"\n- {status}: {count:,} órdenes"
        
        if 'clase_orden' in df_maintenance.columns:
            summary += "\n\n**Top 5 Clases de Orden:**"
            clase_counts = df_maintenance['clase_orden'].value_counts().head(5)
            for clase, count in clase_counts.items():
                summary += f"\n- {clase}: {count:,} órdenes"
        
        if df_equipments is not None:
            summary += f"\n\n**Equipos:**\n- Total de equipos: {len(df_equipments):,}"
            if 'criticidad' in df_equipments.columns:
                crit_counts = df_equipments['criticidad'].value_counts()
                summary += "\n- Distribución por criticidad:"
                for crit, count in crit_counts.items():
                    summary += f"\n  - {crit}: {count:,} equipos"
        
        return summary
    
    def _generate_help_response(self) -> str:
        """Generar respuesta de ayuda"""
        return """
        🤔 **No estoy seguro de qué necesitas. Aquí tienes algunos ejemplos:**
        
        **Para análisis de datos:**
        - "¿Cuántas órdenes hay cerradas?"
        - "Muéstrame el total de órdenes por planificador"
        - "¿Qué equipos tienen más órdenes?"
        
        **Para gráficos:**
        - "Crear un gráfico de barras de órdenes por clase"
        - "Mostrar un gráfico de torta por status"
        - "Gráfico de evolución temporal de órdenes"
        
        **Para ambos:**
        - "Quiero ver las órdenes"
        - "Mostrar datos de mantenimiento"
        - "Analizar los equipos"
        
        ¿Podrías reformular tu pregunta?
        """

def create_universal_chat_interface():
    """Create universal chat interface"""
    
    st.title("🤖 Universal Chat - Intelligent Analysis")
    st.markdown("Ask any question about maintenance. The system will automatically decide whether to generate charts, text analysis, or both.")
    
    # Check available data
    if 'df_maintenance' not in st.session_state or st.session_state.df_maintenance is None:
        st.warning("⚠️ No maintenance data loaded. Please load the data first in the main page.")
        return
    
    # Inicializar procesador universal
    if 'universal_processor' not in st.session_state:
        st.session_state.universal_processor = UniversalChatProcessor()
        st.session_state.universal_processor.initialize_with_data(
            st.session_state.df_maintenance,
            st.session_state.df_equipments
        )
    
    processor = st.session_state.universal_processor
    df_maintenance = st.session_state.df_maintenance
    df_equipments = st.session_state.df_equipments
    
    # Show available data information
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Available Records", f"{len(df_maintenance):,}")
    with col2:
        st.metric("Chat Module", "✅" if CHAT_MODULE_AVAILABLE else "❌")
    with col3:
        st.metric("KPI Module", "✅" if CHAT_KPI_MODULE_AVAILABLE else "❌")
    
    st.markdown("---")
    
    # Universal prompt examples
    st.subheader("💡 Request Examples")
    
    example_prompts = [
        "I want to see the orders",
        "Show maintenance data", 
        "Analyze critical equipment",
        "How many orders are closed?",
        "Create a bar chart of orders",
        "Temporal evolution of maintenance"
    ]
    
    cols = st.columns(2)
    for i, prompt in enumerate(example_prompts):
        with cols[i % 2]:
            if st.button(f"💬 {prompt}", key=f"universal_example_{i}"):
                st.session_state.universal_current_prompt = prompt
                st.rerun()
    
    st.markdown("---")
    
    # Main input
    st.subheader("💬 Ask Your Question")
    
    # Use example prompt if selected
    default_prompt = st.session_state.get('universal_current_prompt', '')
    
    user_prompt = st.text_area(
        "Question or request:",
        value=default_prompt,
        height=100,
        placeholder="Example: 'I want to see the orders' or 'How many orders are closed?' or 'Create a bar chart'"
    )
    
    # Action buttons
    col1, col2 = st.columns([1, 3])
    
    with col1:
        process_request = st.button("🚀 Process", type="primary")
    
    with col2:
        if st.button("🗑️ Clear"):
            if 'universal_current_prompt' in st.session_state:
                del st.session_state.universal_current_prompt
            st.rerun()
    
    # Process request
    if process_request and user_prompt.strip():
        with st.spinner("🤖 Processing your request..."):
            
            result = processor.process_universal_request(
                user_prompt, df_maintenance, df_equipments
            )
            
            # Show intent classification
            col1, col2, col3 = st.columns(3)
            with col1:
                intent_emoji = {
                    'analysis': '📝',
                    'chart': '📊', 
                    'both': '🔄',
                    'unknown': '❓'
                }
                st.metric("Detected Intent", f"{intent_emoji.get(result['intent'], '❓')} {result['intent'].title()}")
            
            with col2:
                st.metric("Confidence", f"{result['confidence']:.1%}")
            
            with col3:
                st.info(f"💭 {result['reasoning']}")
            
            st.markdown("---")
            
            # Show error if exists
            if result.get('error'):
                st.error(f"❌ {result['error']}")
            
            # Show text response
            if result.get('text_response'):
                st.subheader("📝 Analysis")
                st.markdown(result['text_response'])
                st.markdown("---")
            
            # Show chart
            if result.get('chart_figure'):
                st.subheader("📊 Visualization")
                st.plotly_chart(result['chart_figure'], use_container_width=True)
                
                # Show chart configuration
                if result.get('chart_config'):
                    with st.expander("🔧 View Chart Configuration"):
                        st.json(result['chart_config'])
                
                # Show chart data
                if result.get('chart_data') is not None and len(result['chart_data']) > 0:
                    with st.expander("📊 View Chart Data"):
                        st.dataframe(result['chart_data'], use_container_width=True)
                        st.caption(f"Showing {len(result['chart_data'])} processed records")
                
                st.markdown("---")
    
    elif process_request and not user_prompt.strip():
        st.warning("⚠️ Please write your question or request.")
    
    # Help information
    with st.expander("❓ Help and Tips"):
        st.markdown("""
        ### 🎯 How to use Universal Chat
        
        **The system is intelligent and automatically decides what type of response you need:**
        
        **📝 Text Analysis Only:**
        - "How many orders are closed?"
        - "Show me the total orders by planner"
        - "Which equipment has more orders?"
        
        **📊 Charts Only:**
        - "Create a bar chart of orders by class"
        - "Show a pie chart by status"
        - "Temporal evolution chart of orders"
        
        **🔄 Both (Analysis + Chart):**
        - "I want to see the orders"
        - "Show maintenance data"
        - "Analyze critical equipment"
        - "Review preventive maintenance"
        
        **💡 Tips:**
        - Use natural language, no specific commands needed
        - The system learns from your intent and suggests the best response
        - You can be general ("see orders") or specific ("bar chart")
        - If you don't get what you expected, rephrase your question
        """)
    
    # Limpiar prompt actual si existe
    if 'universal_current_prompt' in st.session_state and not user_prompt:
        del st.session_state.universal_current_prompt

# Función principal para integrar con la aplicación
def integrate_universal_chat_to_main_app():
    """Función para integrar Chat Universal en la aplicación principal"""
    create_universal_chat_interface()

if __name__ == "__main__":
    # Test del módulo
    st.set_page_config(page_title="Chat Universal Test", layout="wide")
    create_universal_chat_interface()
