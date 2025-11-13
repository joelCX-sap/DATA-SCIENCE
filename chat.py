import pandas as pd
import json
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Any
from datetime import datetime
import os
import streamlit as st
from hdbcli import dbapi

# Try to import LLM functions
try:
    from dotenv import load_dotenv
    load_dotenv()
    
    from gen_ai_hub.proxy.core.proxy_clients import get_proxy_client
    from gen_ai_hub.proxy.langchain.openai import ChatOpenAI
    
    proxy_client = get_proxy_client('gen-ai-hub')
    MODEL_NAME = "gpt-4.1"
    
    def ask_llm_simple(prompt: str) -> str:
        try:
            llm = ChatOpenAI(proxy_model_name=MODEL_NAME, proxy_client=proxy_client)
            result = llm.invoke(prompt)
            return result.content
        except Exception as e:
            st.error(f"⚠️ LLM Call Error: {e}")
            return "Error calling LLM service. Please check your configuration."
            
except ImportError as e:
    # Fallback when gen_ai_hub is not available
    def ask_llm_simple(prompt: str) -> str:
        return f"""
        **AI Analysis (Demo Mode)**
        
        Based on your question about maintenance data, here's a sample analysis:
        
        **Key Findings:**
        - Your maintenance system shows typical industrial patterns
        - Consider reviewing delayed orders and critical equipment status
        - Focus on improving completion rates and reducing modifications
        
        **Recommendations:**
        - Prioritize maintenance schedules for critical equipment
        - Review scheduling processes for delayed orders
        - Implement preventive maintenance strategies
        - Monitor equipment performance trends
        
        *Note: This is a demonstration response. For real AI analysis, configure the GenAI Hub service.*
        
        **Your Question:** {prompt[:100]}...
        """

# Data Models
@dataclass
class Equipment:
    equipo: str
    ubicacion_tecnica: str
    tipo_objeto: str
    criticidad: str
    denominacion: str

@dataclass
class MaintenanceOrder:
    mandt: str
    orden: str
    sociedad: str
    centro: str
    fecha_entrada: str
    fecha_modificacion: str
    fecha_inicio_extrema: str
    fecha_fin_extrema: str
    clase_orden: str
    clase_actividad: str
    equipo: str
    nombre_sociedad: str
    grupo_planificador: str
    puesto_trabajo: str
    aviso: str
    texto_clase_orden: str
    texto_breve_orden: str
    ubicacion_tecnica: str
    tplnr_2: str
    tplnr_6: str
    tplnr_11: str
    cod_status_sistema: str
    nombre_status_sistema: str
    nro_reserva: str
    cantidad_pedida: str
    cantidad_entregada: str
    entrega_final_reserva: str
    reserva_anulada: str
    no_ejecutada: str
    fecha_no_ejecucion: str
    notificacion: str
    fecha_notif_final: str
    fecha_cierre_tecnico: str
    descripcion_tplnr_2: str
    descripcion_tplnr_6: str
    descripcion_tplnr_11: str
    priorimetro: str
    revision: str

@dataclass
class OrderModification:
    mandt: str
    orden: str
    nro_modificacion: str
    fecha_actualizacion: str
    valor_nuevo: str
    valor_anterior: str

@dataclass
class DateChange:
    orden: str
    value_new: str
    value_old: str

@dataclass
class ActivityType:
    ilart: str
    ilatx: str

class MaintenanceDataManager:
    def __init__(self):
        self.maintenance_orders: List[MaintenanceOrder] = []
        self.equipment: List[Equipment] = []
        self.order_modifications: List[OrderModification] = []
        self.date_changes: List[DateChange] = []
        self.activity_types: List[ActivityType] = []
        self.load_success = False
        self.load_errors = []
        self.data_shapes = {}
    
    def load_data_from_session_state(self, df_maintenance, df_equipments):
        """Load data from Streamlit session state DataFrames"""
        try:
            self.load_errors = []
            self.data_shapes = {}
            
            # Load maintenance orders from DataFrame
            if df_maintenance is not None and not df_maintenance.empty:
                st.info("🔄 Converting maintenance data for chatbot...")
                
                for _, row in df_maintenance.iterrows():
                    try:
                        order_dict = {}
                        # Map all fields with safe conversion
                        for field in MaintenanceOrder.__dataclass_fields__.keys():
                            value = row.get(field, '')
                            if pd.isna(value):
                                order_dict[field] = ''
                            else:
                                order_dict[field] = str(value).strip()
                        
                        order = MaintenanceOrder(**order_dict)
                        self.maintenance_orders.append(order)
                    except Exception as e:
                        continue  # Skip problematic rows
                
                self.data_shapes['MAINTENANCE_ORDERS'] = (len(self.maintenance_orders), len(df_maintenance.columns))
                st.success(f"✅ Converted {len(self.maintenance_orders):,} maintenance orders")
            
            # Load equipment from DataFrame
            if df_equipments is not None and not df_equipments.empty:
                st.info("🔄 Converting equipment data for chatbot...")
                
                for _, row in df_equipments.iterrows():
                    try:
                        eq_dict = {
                            'equipo': str(row.get('equipo', '')).strip() if pd.notna(row.get('equipo', '')) else '',
                            'ubicacion_tecnica': str(row.get('ubicacion_tecnica', '')).strip() if pd.notna(row.get('ubicacion_tecnica', '')) else '',
                            'tipo_objeto': str(row.get('tipo_objeto', '')).strip() if pd.notna(row.get('tipo_objeto', '')) else '',
                            'criticidad': str(row.get('criticidad', '')).strip() if pd.notna(row.get('criticidad', '')) else '',
                            'denominacion': str(row.get('denominacion', '')).strip() if pd.notna(row.get('denominacion', '')) else ''
                        }
                        equipment = Equipment(**eq_dict)
                        self.equipment.append(equipment)
                    except Exception as e:
                        continue  # Skip problematic rows
                
                self.data_shapes['EQUIPMENT'] = (len(self.equipment), len(df_equipments.columns))
                st.success(f"✅ Converted {len(self.equipment):,} equipment records")
            
            self.load_success = len(self.load_errors) == 0
            
            if self.load_success:
                st.success("✅ Data successfully prepared for chatbot!")
            else:
                st.warning(f"⚠️ Data prepared with {len(self.load_errors)} warnings")
                
        except Exception as e:
            error_msg = f"Error preparing data for chatbot: {e}"
            self.load_errors.append(error_msg)
            st.error(error_msg)
            self.load_success = False
    
    def load_data_from_hana(self):
        """Load data from HANA database tables"""
        
        self.load_errors = []
        self.data_shapes = {}
        
        # HANA Cloud Configuration
        HANA_ADDRESS = ''
        HANA_PORT = '443'
        HANA_USER = ''
        HANA_PASSWORD = ''
        HANA_ENCRYPT = 'True'
        
        try:
            st.info("Conectando a HANA Cloud...")
            
            # Connect to HANA
            conn = dbapi.connect(
                address=HANA_ADDRESS,
                port=HANA_PORT,
                user=HANA_USER,
                password=HANA_PASSWORD,
                encrypt=HANA_ENCRYPT == 'True',
                sslValidateCertificate=False
            )
            
            st.success("Conexión exitosa a HANA Cloud")
            
            # Load maintenance orders
            st.info("Cargando órdenes de mantenimiento desde HANA...")
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM "MAINTENANCE_ORDERS"')
            columns = [desc[0] for desc in cursor.description]
            rows = cursor.fetchall()
            
            # Map column names to MaintenanceOrder fields
            column_mapping = {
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
            
            # Create MaintenanceOrder objects
            for row in rows:
                try:
                    order_dict = {}
                    for i, col in enumerate(columns):

                        
                        field = column_mapping.get(col, col.lower())
                        value = row[i]
                        if value is None:
                            order_dict[field] = ''
                        else:
                            order_dict[field] = str(value).strip()
                    
                    # Fill in any missing fields with empty strings
                    for field in [f.name for f in MaintenanceOrder.__dataclass_fields__.values()]:
                        if field not in order_dict:
                            order_dict[field] = ''
                    
                    order = MaintenanceOrder(**order_dict)
                    self.maintenance_orders.append(order)
                except Exception as e:
                    continue  # Skip problematic rows
            
            self.data_shapes['MAINTENANCE_ORDERS'] = (len(self.maintenance_orders), len(columns))
            st.success(f"Cargadas {len(self.maintenance_orders):,} órdenes de mantenimiento")
            
            # Load equipment data
            st.info("Cargando datos de equipos desde HANA...")
            try:
                cursor.execute('SELECT * FROM "EQUIPMENT"')
                columns = [desc[0] for desc in cursor.description]
                rows = cursor.fetchall()
                
                for row in rows:
                    try:
                        eq_dict = {
                            'equipo': str(row[0]).strip() if row[0] is not None else '',
                            'ubicacion_tecnica': str(row[1]).strip() if row[1] is not None else '',
                            'tipo_objeto': str(row[2]).strip() if row[2] is not None else '',
                            'criticidad': str(row[3]).strip() if row[3] is not None else '',
                            'denominacion': str(row[4]).strip() if row[4] is not None else ''
                        }
                        equipment = Equipment(**eq_dict)
                        self.equipment.append(equipment)
                    except Exception as e:
                        continue  # Skip problematic rows
                
                self.data_shapes['EQUIPMENT'] = (len(self.equipment), len(columns))
                st.success(f"Cargados {len(self.equipment):,} registros de equipos")
            except Exception as e:
                error_msg = f"Error al cargar datos de equipos: {e}"
                self.load_errors.append(error_msg)
                st.error(error_msg)
            
            # Close connection
            conn.close()
            
            self.load_success = len(self.load_errors) == 0
            
            if self.load_success:
                st.success("✅ ¡Todos los datos cargados exitosamente desde HANA!")
            else:
                st.warning(f"⚠️ Datos cargados con {len(self.load_errors)} errores")
                
        except Exception as e:
            error_msg = f"Error al conectar a HANA: {e}"
            self.load_errors.append(error_msg)
            st.error(error_msg)
            self.load_success = False
    
    def get_orders_by_status(self, status: str) -> List[MaintenanceOrder]:
        """Get orders filtered by status code"""
        return [order for order in self.maintenance_orders 
                if order.cod_status_sistema == status]
    
    def get_orders_by_equipment(self, equipo: str) -> List[MaintenanceOrder]:
        """Get orders filtered by equipment"""
        return [order for order in self.maintenance_orders 
                if order.equipo == equipo]
    
    def get_orders_by_location(self, location: str) -> List[MaintenanceOrder]:
        """Get orders filtered by technical location"""
        return [order for order in self.maintenance_orders 
                if location in order.ubicacion_tecnica]
    
    def get_critical_equipment(self) -> List[Equipment]:
        """Get equipment with criticality level A"""
        return [eq for eq in self.equipment if eq.criticidad == 'A']
    
    def get_delayed_orders(self) -> List[MaintenanceOrder]:
        """Get orders marked as not executed (delayed)"""
        return [order for order in self.maintenance_orders 
                if order.no_ejecutada == 'X']
    
    def get_detailed_summary(self) -> Dict[str, Any]:
        """Generate comprehensive data summary"""
        
        # Orders by status
        status_counts = {}
        for order in self.maintenance_orders:
            status = order.cod_status_sistema
            status_counts[status] = status_counts.get(status, 0) + 1
        
        # Orders by location
        location_counts = {}
        for order in self.maintenance_orders:
            location = order.descripcion_tplnr_6
            if location:
                location_counts[location] = location_counts.get(location, 0) + 1
        
        # Equipment by criticality
        criticality_counts = {}
        for eq in self.equipment:
            crit = eq.criticidad
            criticality_counts[crit] = criticality_counts.get(crit, 0) + 1
        
        return {
            'total_orders': len(self.maintenance_orders),
            'total_equipment': len(self.equipment),
            'total_modifications': len(self.order_modifications),
            'total_date_changes': len(self.date_changes),
            'status_distribution': status_counts,
            'location_distribution': location_counts,
            'criticality_distribution': criticality_counts,
            'delayed_orders_count': len(self.get_delayed_orders()),
            'data_shapes': self.data_shapes
        }
    
    def prepare_context_for_llm(self, question_type: str) -> str:
        """Prepare contextual data for LLM based on question classification"""
        
        detailed_summary = self.get_detailed_summary()
        
        # Análisis específico por clase de orden
        orders_by_class = {}
        for order in self.maintenance_orders:
            clase = order.clase_orden
            if clase:
                orders_by_class[clase] = orders_by_class.get(clase, 0) + 1
        
        # Análisis específico por grupo planificador
        orders_by_planner = {}
        for order in self.maintenance_orders:
            planificador = order.grupo_planificador
            if planificador:
                orders_by_planner[planificador] = orders_by_planner.get(planificador, 0) + 1
        
        # Análisis de órdenes cerradas
        closed_orders = 0
        closed_orders_by_planner = {}
        for order in self.maintenance_orders:
            if 'CERR' in order.nombre_status_sistema.upper() or 'CLOS' in order.nombre_status_sistema.upper():
                closed_orders += 1
                planificador = order.grupo_planificador
                if planificador:
                    closed_orders_by_planner[planificador] = closed_orders_by_planner.get(planificador, 0) + 1
        
        # Análisis por sociedad
        orders_by_society = {}
        for order in self.maintenance_orders:
            sociedad = order.nombre_sociedad
            if sociedad:
                orders_by_society[sociedad] = orders_by_society.get(sociedad, 0) + 1
        
        context = f"""
        DATOS ESPECÍFICOS DE ÓRDENES DE MANTENIMIENTO TERNIUM:
        
        ESTRUCTURA DE DATOS HANA:
        Las siguientes columnas están disponibles en la base de datos:
        MANDT, ORDEN, SOCIEDAD, CENTRO, FECHAENTRADA, FECHAMODIFICACION, FECHAINICIOEXTREMA, 
        FECHAFINEXTREMA, CLASEORDEN, CLASEACTIVIDAD, EQUIPO, NOMBRESOCIEDAD, GRUPOPLANIFICADOR, 
        PUESTOTRABAJO, AVISO, TEXTOCLASEORDEN, TEXTOBREVEORDEN, UBICACIONTECNICA, TPLNR_2, 
        TPLNR_6, TPLNR_11, CODSTATUSSISTEMA, NOMBRESTATUSSISTEMA, NRO_RESERVA, CANTIDAD_PEDIDA, 
        CANTIDAD_ENTREGADA, ENTREGAFINALRESERVA, RESERVAANULADA, NOEJECUTADA, FECHANOEJECUCION, 
        NOTIFICACION, FECHANOTIFFINAL, FECHACIERRETECNICO, DESCRIPCION_TPLNR_2, DESCRIPCION_TPLNR_6, 
        DESCRIPCION_TPLNR_11, PRIORIMETRO, REVISION
        
        VOLÚMENES ACTUALES:
        - Total de Órdenes: {detailed_summary['total_orders']:,}
        - Total de Equipos: {detailed_summary['total_equipment']:,}
        - Órdenes Cerradas: {closed_orders:,}
        
        ANÁLISIS POR CLASE DE ORDEN:
        {json.dumps(orders_by_class, indent=2, ensure_ascii=False)}
        
        ANÁLISIS POR GRUPO PLANIFICADOR:
        {json.dumps(orders_by_planner, indent=2, ensure_ascii=False)}
        
        ANÁLISIS POR SOCIEDAD:
        {json.dumps(orders_by_society, indent=2, ensure_ascii=False)}
        
        ÓRDENES CERRADAS POR PLANIFICADOR:
        {json.dumps(closed_orders_by_planner, indent=2, ensure_ascii=False)}
        
        DISTRIBUCIÓN DE ESTADOS DEL SISTEMA:
        {json.dumps(detailed_summary['status_distribution'], indent=2, ensure_ascii=False)}
        
        PREGUNTAS ESPECÍFICAS QUE DEBES PODER RESPONDER:
        1. "Muéstrame el total de órdenes por clase de orden" - Usar campo CLASEORDEN
        2. "Muestra el total de órdenes por grupo planificador" - Usar campo GRUPOPLANIFICADOR  
        3. "¿Cuántas ordenes con estatus cerrado hay?" - Usar campo NOMBRESTATUSSISTEMA (buscar "CERR" o "CLOS")
        4. "¿Cuántas ordenes hay, agrupadas por sociedad?" - Usar campo NOMBRESOCIEDAD
        5. "¿Qué planificador cerró más ordenes?" - Combinar GRUPOPLANIFICADOR con NOMBRESTATUSSISTEMA
        """
        
        return context

class MaintenanceQuestionHandler:
    def __init__(self, data_manager: MaintenanceDataManager):
        self.data_manager = data_manager
    
    def answer_question(self, question: str) -> str:
        """Process maintenance question and generate LLM response"""
        
        # Classify question type and prepare context
        question_type = self._classify_question(question)
        context = self.data_manager.prepare_context_for_llm(question_type)
        
        # Create enhanced prompt for LLM
        prompt = f"""
        Eres un analista experto en datos de mantenimiento para TERNIUM ARGENTINA S.A. Tienes acceso a datos reales de órdenes de mantenimiento de la base de datos HANA.
        
        PREGUNTA DEL USUARIO: {question}
        
        DATOS DISPONIBLES DE LA BASE DE DATOS HANA:
        {context}
        
        INSTRUCCIONES ESPECÍFICAS:
        1. Responde ÚNICAMENTE basándote en los datos proporcionados arriba
        2. Usa los números exactos que aparecen en el contexto
        3. Si la pregunta es sobre:
           - "total de órdenes por clase de orden" → Usa los datos de ANÁLISIS POR CLASE DE ORDEN
           - "total de órdenes por grupo planificador" → Usa los datos de ANÁLISIS POR GRUPO PLANIFICADOR
           - "órdenes con estatus cerrado" → Usa el número de Órdenes Cerradas
           - "órdenes agrupadas por sociedad" → Usa los datos de ANÁLISIS POR SOCIEDAD
           - "qué planificador cerró más órdenes" → Usa los datos de ÓRDENES CERRADAS POR PLANIFICADOR
        4. Presenta los datos en formato de tabla o lista clara
        5. NO inventes datos ni hagas suposiciones
        6. Si no tienes los datos específicos, di claramente que no están disponibles
        7. Sé conciso y directo en tu respuesta
        
        FORMATO DE RESPUESTA:
        - Título claro de la respuesta
        - Datos específicos en formato tabla/lista
        - Breve análisis de los hallazgos principales
        - Una recomendación práctica basada en los datos
        """
        
        return ask_llm_simple(prompt)
    
    def _classify_question(self, question: str) -> str:
        """Classify question type to determine appropriate data context"""
        question_lower = question.lower()
        
        if any(word in question_lower for word in ['rendimiento', 'performance', 'completitud', 'completion', 'tasa', 'rate', 'eficiencia', 'efficiency', 'cronograma', 'schedule', 'kpi']):
            return "performance"
        elif any(word in question_lower for word in ['equipo', 'equipment', 'máquina', 'machine', 'activo', 'asset', 'crítico', 'critical', 'emergencia', 'emergency', 'falla', 'failure']):
            return "equipment"
        elif any(word in question_lower for word in ['modificación', 'modification', 'reprogramar', 'reschedule', 'cambio', 'change', 'retraso', 'delay', 'postpone', 'reprogram']):
            return "modifications"
        elif any(word in question_lower for word in ['ubicación', 'location', 'planta', 'plant', 'área', 'area', 'sección', 'section', 'donde', 'where', 'sitio', 'site']):
            return "locations"
        else:
            return "general"

def create_chat_interface():
    """Create the chat interface for maintenance data queries"""
    st.header("🤖 Asistente IA de Mantenimiento")
    st.markdown("Haz preguntas sobre los datos de mantenimiento y obtén análisis inteligentes.")
    
    # Initialize chat components
    if 'chat_data_manager' not in st.session_state:
        st.session_state.chat_data_manager = None
    if 'chat_question_handler' not in st.session_state:
        st.session_state.chat_question_handler = None
    if 'chat_messages' not in st.session_state:
        st.session_state.chat_messages = []
    
    # Check if main data is loaded
    if 'df_maintenance' not in st.session_state or st.session_state.df_maintenance is None:
        st.warning("⚠️ No hay datos de mantenimiento cargados. Por favor, carga los datos primero en la página principal.")
        return
    
    # Initialize or update chat data manager
    if st.session_state.chat_data_manager is None:
        with st.spinner("🔄 Preparando datos para el chatbot..."):
            st.session_state.chat_data_manager = MaintenanceDataManager()
            st.session_state.chat_data_manager.load_data_from_session_state(
                st.session_state.df_maintenance,
                st.session_state.df_equipments
            )
            st.session_state.chat_question_handler = MaintenanceQuestionHandler(
                st.session_state.chat_data_manager
            )
    
    # Display data summary
    if st.session_state.chat_data_manager and st.session_state.chat_data_manager.load_success:
        summary = st.session_state.chat_data_manager.get_detailed_summary()
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Órdenes Disponibles", f"{summary['total_orders']:,}")
        with col2:
            st.metric("Equipos Disponibles", f"{summary['total_equipment']:,}")
        with col3:
            st.metric("Órdenes Retrasadas", f"{summary['delayed_orders_count']:,}")
        with col4:
            critical_equipment = len(st.session_state.chat_data_manager.get_critical_equipment())
            st.metric("Equipos Críticos", f"{critical_equipment:,}")
    
    st.markdown("---")
    
    # Example questions
    st.subheader("💡 Preguntas Específicas")
    example_questions = [
        "Muéstrame el total de órdenes por clase de orden",
        "Muestra el total de órdenes por grupo planificador", 
        "¿Cuántas ordenes con estatus cerrado hay?",
        "¿Cuántas ordenes hay, agrupadas por sociedad?",
        "¿Qué planificador cerró más ordenes?"
    ]
    
    cols = st.columns(len(example_questions))
    for i, question in enumerate(example_questions):
        with cols[i]:
            if st.button(f"📝 {question[:30]}...", key=f"example_{i}", help=question):
                st.session_state.chat_messages.append({"role": "user", "content": question})
                # Process the question
                if st.session_state.chat_question_handler:
                    with st.spinner("🤔 Analizando datos..."):
                        response = st.session_state.chat_question_handler.answer_question(question)
                        st.session_state.chat_messages.append({"role": "assistant", "content": response})
                st.rerun()
    
    st.markdown("---")
    
    # Chat interface
    st.subheader("💬 Chat")
    
    # Display chat messages
    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Haz una pregunta sobre los datos de mantenimiento..."):
        # Add user message
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate and display assistant response
        if st.session_state.chat_question_handler:
            with st.chat_message("assistant"):
                with st.spinner("🤔 Analizando datos..."):
                    response = st.session_state.chat_question_handler.answer_question(prompt)
                    st.markdown(response)
                    st.session_state.chat_messages.append({"role": "assistant", "content": response})
        else:
            with st.chat_message("assistant"):
                st.error("❌ Error: El manejador de preguntas no está inicializado.")
    
    # Clear chat button
    if st.button("🗑️ Limpiar Chat"):
        st.session_state.chat_messages = []
        st.rerun()

# Test the imports
if __name__ == "__main__":
    print("✅ MaintenanceDataManager importado exitosamente")
    print("✅ MaintenanceQuestionHandler importado exitosamente")
    print("✅ create_chat_interface importado exitosamente")
    
    # Test instantiation
    try:
        dm = MaintenanceDataManager()
        qh = MaintenanceQuestionHandler(dm)
        print("✅ Las clases pueden ser instanciadas")
    except Exception as e:
        print(f"❌ Error instanciando clases: {e}")
