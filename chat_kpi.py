import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import re
from dataclasses import dataclass, asdict

# Import LLM functionality
try:
    from dotenv import load_dotenv
    load_dotenv()
    
    from gen_ai_hub.proxy.core.proxy_clients import get_proxy_client
    from gen_ai_hub.proxy.langchain.openai import ChatOpenAI
    
    proxy_client = get_proxy_client('gen-ai-hub')
    MODEL_NAME = "gpt-4.1"
    
    def ask_llm_for_chart(prompt: str) -> str:
        try:
            llm = ChatOpenAI(proxy_model_name=MODEL_NAME, proxy_client=proxy_client)
            result = llm.invoke(prompt)
            return result.content
        except Exception as e:
            st.error(f"⚠️ Error en llamada LLM: {e}")
            return None
            
except ImportError as e:
    def ask_llm_for_chart(prompt: str) -> str:
        # Fallback con respuestas predefinidas cuando no hay LLM disponible
        prompt_lower = prompt.lower()
        
        if "barras" in prompt_lower and "orden" in prompt_lower:
            return """
            {
                "chart_type": "bar",
                "title": "Órdenes de Mantenimiento por Clase",
                "x_column": "clase_orden",
                "y_column": "count",
                "aggregation": "count",
                "group_by": "clase_orden",
                "filters": [],
                "description": "Gráfico de barras mostrando la cantidad de órdenes por clase de orden"
            }
            """
        elif "pie" in prompt_lower or "torta" in prompt_lower:
            return """
            {
                "chart_type": "pie",
                "title": "Distribución de Órdenes por Status",
                "x_column": "nombre_status_sistema",
                "y_column": "count",
                "aggregation": "count",
                "group_by": "nombre_status_sistema",
                "filters": [],
                "description": "Gráfico de torta mostrando la distribución de órdenes por status"
            }
            """
        elif "línea" in prompt_lower or "tiempo" in prompt_lower:
            return """
            {
                "chart_type": "line",
                "title": "Evolución de Órdenes en el Tiempo",
                "x_column": "fecha_entrada",
                "y_column": "count",
                "aggregation": "count",
                "group_by": "fecha_entrada",
                "filters": [],
                "description": "Gráfico de líneas mostrando la evolución temporal de órdenes"
            }
            """
        else:
            return """
            {
                "chart_type": "bar",
                "title": "Análisis de Órdenes de Mantenimiento",
                "x_column": "clase_orden",
                "y_column": "count",
                "aggregation": "count",
                "group_by": "clase_orden",
                "filters": [],
                "description": "Gráfico de barras por defecto"
            }
            """

@dataclass
class ChartConfig:
    chart_type: str  # 'bar', 'pie', 'line', 'scatter', 'histogram'
    title: str
    x_column: str
    y_column: str
    aggregation: str  # 'count', 'sum', 'avg', 'max', 'min'
    group_by: str
    filters: List[Dict[str, Any]]
    description: str
    color_column: Optional[str] = None
    size_column: Optional[str] = None

class ChatKPIGenerator:
    def __init__(self):
        self.available_columns = [
            'MANDT', 'ORDEN', 'SOCIEDAD', 'CENTRO', 'FECHAENTRADA', 'FECHAMODIFICACION', 
            'FECHAINICIOEXTREMA', 'FECHAFINEXTREMA', 'CLASEORDEN', 'CLASEACTIVIDAD', 
            'EQUIPO', 'NOMBRESOCIEDAD', 'GRUPOPLANIFICADOR', 'PUESTOTRABAJO', 'AVISO', 
            'TEXTOCLASEORDEN', 'TEXTOBREVEORDEN', 'UBICACIONTECNICA', 'TPLNR_2', 
            'TPLNR_6', 'TPLNR_11', 'CODSTATUSSISTEMA', 'NOMBRESTATUSSISTEMA', 
            'NRO_RESERVA', 'CANTIDAD_PEDIDA', 'CANTIDAD_ENTREGADA', 'ENTREGAFINALRESERVA', 
            'RESERVAANULADA', 'NOEJECUTADA', 'FECHANOEJECUCION', 'NOTIFICACION', 
            'FECHANOTIFFINAL', 'FECHACIERRETECNICO', 'DESCRIPCION_TPLNR_2', 
            'DESCRIPCION_TPLNR_6', 'DESCRIPCION_TPLNR_11', 'PRIORIMETRO', 'REVISION'
        ]
        
        # Mapeo de columnas HANA a nombres de DataFrame
        self.column_mapping = {
            'MANDT': 'mandt', 'ORDEN': 'orden', 'SOCIEDAD': 'sociedad', 'CENTRO': 'centro',
            'FECHAENTRADA': 'fecha_entrada', 'FECHAMODIFICACION': 'fecha_modificacion',
            'FECHAINICIOEXTREMA': 'fecha_inicio_extrema', 'FECHAFINEXTREMA': 'fecha_fin_extrema',
            'CLASEORDEN': 'clase_orden', 'CLASEACTIVIDAD': 'clase_actividad', 'EQUIPO': 'equipo',
            'NOMBRESOCIEDAD': 'nombre_sociedad', 'GRUPOPLANIFICADOR': 'grupo_planificador',
            'PUESTOTRABAJO': 'puesto_trabajo', 'AVISO': 'aviso', 'TEXTOCLASEORDEN': 'texto_clase_orden',
            'TEXTOBREVEORDEN': 'texto_breve_orden', 'UBICACIONTECNICA': 'ubicacion_tecnica',
            'TPLNR_2': 'tplnr_2', 'TPLNR_6': 'tplnr_6', 'TPLNR_11': 'tplnr_11',
            'CODSTATUSSISTEMA': 'cod_status_sistema', 'NOMBRESTATUSSISTEMA': 'nombre_status_sistema',
            'NRO_RESERVA': 'nro_reserva', 'CANTIDAD_PEDIDA': 'cantidad_pedida',
            'CANTIDAD_ENTREGADA': 'cantidad_entregada', 'ENTREGAFINALRESERVA': 'entrega_final_reserva',
            'RESERVAANULADA': 'reserva_anulada', 'NOEJECUTADA': 'no_ejecutada',
            'FECHANOEJECUCION': 'fecha_no_ejecucion', 'NOTIFICACION': 'notificacion',
            'FECHANOTIFFINAL': 'fecha_notif_final', 'FECHACIERRETECNICO': 'fecha_cierre_tecnico',
            'DESCRIPCION_TPLNR_2': 'descripcion_tplnr_2', 'DESCRIPCION_TPLNR_6': 'descripcion_tplnr_6',
            'DESCRIPCION_TPLNR_11': 'descripcion_tplnr_11', 'PRIORIMETRO': 'priorimetro',
            'REVISION': 'revision'
        }
    
    def analyze_data_context(self, df_maintenance: pd.DataFrame) -> Dict[str, Any]:
        """Analizar el contexto de los datos para generar mejores gráficos"""
        context = {
            'total_records': len(df_maintenance),
            'columns_available': list(df_maintenance.columns),
            'date_columns': [],
            'categorical_columns': [],
            'numeric_columns': [],
            'sample_values': {}
        }
        
        # Identificar tipos de columnas
        for col in df_maintenance.columns:
            if df_maintenance[col].dtype in ['datetime64[ns]', 'datetime64[ns, UTC]']:
                context['date_columns'].append(col)
            elif df_maintenance[col].dtype in ['object', 'string']:
                context['categorical_columns'].append(col)
                # Obtener valores únicos de muestra
                unique_values = df_maintenance[col].dropna().unique()[:10]
                context['sample_values'][col] = list(unique_values)
            elif df_maintenance[col].dtype in ['int64', 'float64', 'int32', 'float32']:
                context['numeric_columns'].append(col)
        
        # Análisis específico de distribuciones
        key_distributions = {}
        
        # Distribución por clase de orden
        if 'clase_orden' in df_maintenance.columns:
            key_distributions['clase_orden'] = df_maintenance['clase_orden'].value_counts().head(10).to_dict()
        
        # Distribución por status
        if 'nombre_status_sistema' in df_maintenance.columns:
            key_distributions['status'] = df_maintenance['nombre_status_sistema'].value_counts().head(10).to_dict()
        
        # Distribución por planificador
        if 'grupo_planificador' in df_maintenance.columns:
            key_distributions['planificador'] = df_maintenance['grupo_planificador'].value_counts().head(10).to_dict()
        
        # Distribución por sociedad
        if 'nombre_sociedad' in df_maintenance.columns:
            key_distributions['sociedad'] = df_maintenance['nombre_sociedad'].value_counts().to_dict()
        
        context['key_distributions'] = key_distributions
        
        return context
    
    def generate_chart_config(self, user_prompt: str, df_maintenance: pd.DataFrame) -> Optional[ChartConfig]:
        """Generar configuración de gráfico basada en el prompt del usuario"""
        
        # Analizar contexto de datos
        context = self.analyze_data_context(df_maintenance)
        
        # Crear prompt para el LLM
        llm_prompt = f"""
        Eres un experto en visualización de datos para mantenimiento industrial de TERNIUM. 
        El usuario quiere crear un gráfico basado en su solicitud.

        SOLICITUD DEL USUARIO: "{user_prompt}"

        CONTEXTO DE DATOS DISPONIBLES:
        - Total de registros: {context['total_records']:,}
        - Columnas categóricas disponibles: {context['categorical_columns']}
        - Columnas numéricas disponibles: {context['numeric_columns']}
        - Columnas de fecha disponibles: {context['date_columns']}
        
        DISTRIBUCIONES CLAVE:
        {json.dumps(context['key_distributions'], indent=2, ensure_ascii=False)}

        MAPEO DE COLUMNAS HANA A DATAFRAME:
        {json.dumps(self.column_mapping, indent=2, ensure_ascii=False)}

        INSTRUCCIONES:
        1. Analiza la solicitud del usuario y determina el tipo de gráfico más apropiado
        2. Selecciona las columnas correctas del DataFrame (usa los nombres mapeados, no los de HANA)
        3. Define la agregación apropiada (count, sum, avg, etc.)
        4. Sugiere filtros si es relevante
        5. Responde ÚNICAMENTE en formato JSON válido

        TIPOS DE GRÁFICO DISPONIBLES:
        - "bar": Gráfico de barras (para comparar categorías)
        - "pie": Gráfico de torta (para mostrar proporciones)
        - "line": Gráfico de líneas (para tendencias temporales)
        - "scatter": Gráfico de dispersión (para correlaciones)
        - "histogram": Histograma (para distribuciones)

        EJEMPLOS DE RESPUESTA:
        Para "crear un gráfico de barras de órdenes por clase":
        {{
            "chart_type": "bar",
            "title": "Órdenes de Mantenimiento por Clase",
            "x_column": "clase_orden",
            "y_column": "count",
            "aggregation": "count",
            "group_by": "clase_orden",
            "filters": [],
            "description": "Gráfico de barras mostrando la cantidad de órdenes por clase de orden",
            "color_column": null,
            "size_column": null
        }}

        Para "mostrar evolución temporal de órdenes":
        {{
            "chart_type": "line",
            "title": "Evolución Temporal de Órdenes",
            "x_column": "fecha_entrada",
            "y_column": "count",
            "aggregation": "count",
            "group_by": "fecha_entrada",
            "filters": [],
            "description": "Gráfico de líneas mostrando la evolución de órdenes en el tiempo",
            "color_column": null,
            "size_column": null
        }}

        RESPONDE ÚNICAMENTE CON EL JSON:
        """
        
        # Llamar al LLM
        llm_response = ask_llm_for_chart(llm_prompt)
        
        if not llm_response:
            return None
        
        try:
            # Parsear respuesta JSON
            config_data = json.loads(llm_response)
            
            # Validar y crear ChartConfig
            chart_config = ChartConfig(
                chart_type=config_data.get('chart_type', 'bar'),
                title=config_data.get('title', 'Gráfico de Mantenimiento'),
                x_column=config_data.get('x_column', 'clase_orden'),
                y_column=config_data.get('y_column', 'count'),
                aggregation=config_data.get('aggregation', 'count'),
                group_by=config_data.get('group_by', 'clase_orden'),
                filters=config_data.get('filters', []),
                description=config_data.get('description', 'Gráfico generado automáticamente'),
                color_column=config_data.get('color_column'),
                size_column=config_data.get('size_column')
            )
            
            return chart_config
            
        except json.JSONDecodeError as e:
            st.error(f"Error parseando respuesta del LLM: {e}")
            st.text("Respuesta del LLM:")
            st.text(llm_response)
            return None
        except Exception as e:
            st.error(f"Error generando configuración de gráfico: {e}")
            return None
    
    def prepare_data_for_chart(self, df_maintenance: pd.DataFrame, config: ChartConfig) -> pd.DataFrame:
        """Preparar datos según la configuración del gráfico"""
        
        df_work = df_maintenance.copy()
        
        # Aplicar filtros si existen
        for filter_config in config.filters:
            column = filter_config.get('column')
            operator = filter_config.get('operator', '==')
            value = filter_config.get('value')
            
            if column in df_work.columns:
                if operator == '==':
                    df_work = df_work[df_work[column] == value]
                elif operator == '!=':
                    df_work = df_work[df_work[column] != value]
                elif operator == '>':
                    df_work = df_work[df_work[column] > value]
                elif operator == '<':
                    df_work = df_work[df_work[column] < value]
                elif operator == 'contains':
                    df_work = df_work[df_work[column].str.contains(str(value), na=False)]
        
        # Preparar datos según el tipo de agregación
        if config.aggregation == 'count':
            if config.chart_type in ['bar', 'pie']:
                # Agrupar y contar
                df_result = df_work.groupby(config.group_by).size().reset_index(name='count')
                df_result = df_result.sort_values('count', ascending=False)
            elif config.chart_type == 'line':
                # Para gráficos de línea con fechas
                if config.x_column in df_work.columns and df_work[config.x_column].dtype.name.startswith('datetime'):
                    df_work['period'] = df_work[config.x_column].dt.to_period('M')
                    df_result = df_work.groupby('period').size().reset_index(name='count')
                    df_result['period'] = df_result['period'].astype(str)
                    df_result = df_result.rename(columns={'period': config.x_column})
                else:
                    df_result = df_work.groupby(config.group_by).size().reset_index(name='count')
            else:
                df_result = df_work.groupby(config.group_by).size().reset_index(name='count')
        
        elif config.aggregation in ['sum', 'avg', 'max', 'min']:
            # Agregaciones numéricas
            if config.y_column in df_work.columns:
                agg_func = {
                    'sum': 'sum',
                    'avg': 'mean',
                    'max': 'max',
                    'min': 'min'
                }[config.aggregation]
                
                df_result = df_work.groupby(config.group_by)[config.y_column].agg(agg_func).reset_index()
            else:
                # Fallback a count si la columna no existe
                df_result = df_work.groupby(config.group_by).size().reset_index(name='count')
                config.y_column = 'count'
        
        else:
            # Fallback por defecto
            df_result = df_work.groupby(config.group_by).size().reset_index(name='count')
            config.y_column = 'count'
        
        return df_result
    
    def create_chart(self, df_data: pd.DataFrame, config: ChartConfig) -> go.Figure:
        """Crear el gráfico usando Plotly"""
        
        try:
            if config.chart_type == 'bar':
                fig = px.bar(
                    df_data,
                    x=config.x_column,
                    y=config.y_column,
                    title=config.title,
                    color=config.color_column if config.color_column and config.color_column in df_data.columns else None
                )
                fig.update_layout(xaxis_tickangle=-45)
            
            elif config.chart_type == 'pie':
                fig = px.pie(
                    df_data,
                    values=config.y_column,
                    names=config.x_column,
                    title=config.title
                )
            
            elif config.chart_type == 'line':
                fig = px.line(
                    df_data,
                    x=config.x_column,
                    y=config.y_column,
                    title=config.title,
                    markers=True,
                    color=config.color_column if config.color_column and config.color_column in df_data.columns else None
                )
            
            elif config.chart_type == 'scatter':
                fig = px.scatter(
                    df_data,
                    x=config.x_column,
                    y=config.y_column,
                    title=config.title,
                    color=config.color_column if config.color_column and config.color_column in df_data.columns else None,
                    size=config.size_column if config.size_column and config.size_column in df_data.columns else None
                )
            
            elif config.chart_type == 'histogram':
                fig = px.histogram(
                    df_data,
                    x=config.x_column,
                    title=config.title,
                    color=config.color_column if config.color_column and config.color_column in df_data.columns else None
                )
            
            else:
                # Fallback a gráfico de barras
                fig = px.bar(
                    df_data,
                    x=config.x_column,
                    y=config.y_column,
                    title=config.title
                )
            
            # Personalizar layout
            fig.update_layout(
                height=500,
                showlegend=True,
                title_font_size=16,
                title_x=0.5
            )
            
            return fig
            
        except Exception as e:
            st.error(f"Error creando gráfico: {e}")
            # Crear gráfico básico de fallback
            fig = go.Figure()
            fig.add_annotation(
                text=f"Error creando gráfico: {str(e)}",
                xref="paper", yref="paper",
                x=0.5, y=0.5,
                showarrow=False
            )
            return fig

def create_chat_kpi_interface():
    """Crear interfaz principal para Chat KPI"""
    
    st.title("📊 Chat KPI - Gráficos Inteligentes")
    st.markdown("Describe el gráfico que quieres ver y la IA lo generará automáticamente.")
    
    # Verificar datos disponibles
    if 'df_maintenance' not in st.session_state or st.session_state.df_maintenance is None:
        st.warning("⚠️ No hay datos de mantenimiento cargados. Por favor, carga los datos primero en la página principal.")
        return
    
    # Inicializar generador de KPI
    if 'chat_kpi_generator' not in st.session_state:
        st.session_state.chat_kpi_generator = ChatKPIGenerator()
    
    generator = st.session_state.chat_kpi_generator
    df_maintenance = st.session_state.df_maintenance
    
    # Mostrar información de datos disponibles
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Registros Disponibles", f"{len(df_maintenance):,}")
    with col2:
        st.metric("Columnas Disponibles", len(df_maintenance.columns))
    with col3:
        date_cols = [col for col in df_maintenance.columns if df_maintenance[col].dtype.name.startswith('datetime')]
        st.metric("Columnas de Fecha", len(date_cols))
    
    st.markdown("---")
    
    # Ejemplos de prompts
    st.subheader("💡 Ejemplos de Solicitudes")
    
    example_prompts = [
        "Crear un gráfico de barras de órdenes por clase de orden",
        "Mostrar un gráfico de torta de órdenes por status del sistema",
        "Generar un gráfico de líneas de la evolución temporal de órdenes",
        "Crear un gráfico de barras de órdenes por grupo planificador",
        "Mostrar la distribución de órdenes por sociedad en un gráfico de barras",
        "Crear un histograma del tiempo de resolución de órdenes"
    ]
    
    cols = st.columns(2)
    for i, prompt in enumerate(example_prompts):
        with cols[i % 2]:
            if st.button(f"📊 {prompt}", key=f"example_prompt_{i}"):
                st.session_state.current_prompt = prompt
                st.rerun()
    
    st.markdown("---")
    
    # Input principal
    st.subheader("🎯 Describe tu Gráfico")
    
    # Usar prompt de ejemplo si está seleccionado
    default_prompt = st.session_state.get('current_prompt', '')
    
    user_prompt = st.text_area(
        "Describe el gráfico que quieres crear:",
        value=default_prompt,
        height=100,
        placeholder="Ejemplo: 'Crear un gráfico de barras mostrando las órdenes por clase de orden'"
    )
    
    # Botón para generar gráfico
    col1, col2 = st.columns([1, 3])
    
    with col1:
        generate_chart = st.button("🚀 Generar Gráfico", type="primary")
    
    with col2:
        if st.button("🗑️ Limpiar"):
            if 'current_prompt' in st.session_state:
                del st.session_state.current_prompt
            st.rerun()
    
    # Generar y mostrar gráfico
    if generate_chart and user_prompt.strip():
        with st.spinner("🤖 Analizando solicitud y generando gráfico..."):
            
            # Generar configuración del gráfico
            chart_config = generator.generate_chart_config(user_prompt, df_maintenance)
            
            if chart_config:
                st.success("✅ Configuración de gráfico generada exitosamente!")
                
                # Mostrar configuración generada
                with st.expander("🔧 Ver Configuración Generada"):
                    config_dict = asdict(chart_config)
                    st.json(config_dict)
                
                # Preparar datos
                try:
                    df_chart_data = generator.prepare_data_for_chart(df_maintenance, chart_config)
                    
                    if len(df_chart_data) == 0:
                        st.warning("⚠️ No se encontraron datos para el gráfico con los filtros aplicados.")
                    else:
                        # Crear y mostrar gráfico
                        fig = generator.create_chart(df_chart_data, chart_config)
                        
                        st.subheader(f"📈 {chart_config.title}")
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Mostrar descripción
                        st.info(f"📝 **Descripción:** {chart_config.description}")
                        
                        # Mostrar datos utilizados
                        with st.expander("📊 Ver Datos del Gráfico"):
                            st.dataframe(df_chart_data, use_container_width=True)
                            st.caption(f"Mostrando {len(df_chart_data)} registros procesados")
                        
                        # Estadísticas adicionales
                        if chart_config.y_column in df_chart_data.columns:
                            col1, col2, col3, col4 = st.columns(4)
                            
                            with col1:
                                total_value = df_chart_data[chart_config.y_column].sum()
                                st.metric("Total", f"{total_value:,.0f}")
                            
                            with col2:
                                avg_value = df_chart_data[chart_config.y_column].mean()
                                st.metric("Promedio", f"{avg_value:,.1f}")
                            
                            with col3:
                                max_value = df_chart_data[chart_config.y_column].max()
                                st.metric("Máximo", f"{max_value:,.0f}")
                            
                            with col4:
                                categories = len(df_chart_data)
                                st.metric("Categorías", categories)
                
                except Exception as e:
                    st.error(f"❌ Error preparando datos para el gráfico: {e}")
                    st.info("💡 Intenta con una solicitud más específica o verifica que las columnas mencionadas existan.")
            
            else:
                st.error("❌ No se pudo generar la configuración del gráfico.")
                st.info("💡 Intenta reformular tu solicitud de manera más específica.")
    
    elif generate_chart and not user_prompt.strip():
        st.warning("⚠️ Por favor, describe el gráfico que quieres crear.")
    
    st.markdown("---")
    
    # Información de ayuda
    with st.expander("❓ Ayuda y Consejos"):
        st.markdown("""
        ### 🎯 Cómo usar Chat KPI
        
        **Tipos de gráficos que puedes solicitar:**
        - **Gráficos de barras**: "gráfico de barras de...", "mostrar barras de..."
        - **Gráficos de torta/pie**: "gráfico de torta de...", "distribución en pie de..."
        - **Gráficos de líneas**: "evolución temporal de...", "tendencia de..."
        - **Histogramas**: "distribución de...", "histograma de..."
        
        **Columnas principales disponibles:**
        - `clase_orden`: Clase de la orden de mantenimiento
        - `nombre_status_sistema`: Estado actual de la orden
        - `grupo_planificador`: Grupo responsable de la planificación
        - `nombre_sociedad`: Sociedad/empresa
        - `equipo`: Código del equipo
        - `fecha_entrada`: Fecha de creación de la orden
        - `fecha_cierre_tecnico`: Fecha de cierre técnico
        - `ubicacion_tecnica`: Ubicación técnica del equipo
        
        **Ejemplos de solicitudes efectivas:**
        - "Crear un gráfico de barras mostrando la cantidad de órdenes por clase de orden"
        - "Mostrar un gráfico de torta con la distribución de órdenes por status del sistema"
        - "Generar un gráfico de líneas de la evolución mensual de órdenes creadas"
        - "Crear un gráfico de barras de órdenes por grupo planificador, ordenado de mayor a menor"
        
        **Consejos:**
        - Sé específico sobre el tipo de gráfico que quieres
        - Menciona las columnas o conceptos que te interesan
        - Puedes pedir ordenamientos (mayor a menor, etc.)
        - Si algo no funciona, intenta reformular la solicitud
        """)
    
    # Limpiar prompt actual si existe
    if 'current_prompt' in st.session_state and not user_prompt:
        del st.session_state.current_prompt

# Función principal para integrar con la aplicación
def integrate_chat_kpi_to_main_app():
    """Función para integrar Chat KPI en la aplicación principal"""
    create_chat_kpi_interface()

if __name__ == "__main__":
    # Test del módulo
    st.set_page_config(page_title="Chat KPI Test", layout="wide")
    create_chat_kpi_interface()
