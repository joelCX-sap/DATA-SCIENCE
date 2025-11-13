import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from hdbcli import dbapi
from datetime import datetime, timedelta
import numpy as np
from typing import Dict, List, Tuple
import logging
import pickle
import os
from pathlib import Path

# Import chat functionality
try:
    from chat import create_chat_interface
    CHAT_AVAILABLE = True
except ImportError as e:
    CHAT_AVAILABLE = False
    st.error(f"⚠️ Chat functionality not available: {e}")

# Import AI KPI functionality
try:
    from ai_kpi import create_ai_kpi_interface
    AI_KPI_AVAILABLE = True
except ImportError as e:
    AI_KPI_AVAILABLE = False
    st.error(f"⚠️ AI KPI functionality not available: {e}")

# Import Chat KPI functionality
try:
    from chat_kpi import create_chat_kpi_interface
    CHAT_KPI_AVAILABLE = True
except ImportError as e:
    CHAT_KPI_AVAILABLE = False
    st.error(f"⚠️ Chat KPI functionality not available: {e}")

# Import Universal Chat functionality
try:
    from chat_universal import create_universal_chat_interface
    UNIVERSAL_CHAT_AVAILABLE = True
except ImportError as e:
    UNIVERSAL_CHAT_AVAILABLE = False
    st.error(f"⚠️ Universal Chat functionality not available: {e}")

# Import Advanced AI Chat functionality
try:
    from chat_advanced_ai import create_advanced_chat_interface
    ADVANCED_AI_CHAT_AVAILABLE = True
except ImportError as e:
    ADVANCED_AI_CHAT_AVAILABLE = False
    st.error(f"⚠️ Advanced AI Chat functionality not available: {e}")

# Import Data Science functionality
try:
    from data_science import create_data_science_interface
    DATA_SCIENCE_AVAILABLE = True
except ImportError as e:
    DATA_SCIENCE_AVAILABLE = False
    st.error(f"⚠️ Data Science functionality not available: {e}")

# Import Optimized Data Science functionality
try:
    from chat_data_science_optimized import create_optimized_data_science_interface
    OPTIMIZED_DATA_SCIENCE_AVAILABLE = True
except ImportError as e:
    OPTIMIZED_DATA_SCIENCE_AVAILABLE = False
    st.error(f"⚠️ Optimized Data Science functionality not available: {e}")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Maintenance Dashboard",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Application configuration
MAX_RECORDS = 100000  # Configurable: maximum number of records to load
ENABLE_FULL_LOAD = False  # By default, limited load for better performance
CHUNK_SIZE = 50000  # Chunk size for batch loading

# Persistence configuration
DATA_DIR = Path("data_cache")
DATA_DIR.mkdir(exist_ok=True)
MAINTENANCE_FILE = DATA_DIR / "maintenance_orders.pkl"
EQUIPMENTS_FILE = DATA_DIR / "equipments.pkl"
METADATA_FILE = DATA_DIR / "metadata.pkl"
HANA_CONFIG = {
    'address': '',
    'port': 443,
    'user': '',
    'password': '',
    'encrypt': True
}

# Column mapping for MAINTENANCE_ORDERS
MAINTENANCE_COLUMNS = {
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

@st.cache_resource(ttl=300)  # Resource cache for 5 minutes
def get_hana_connection():
    """Get HANA Cloud connection"""
    try:
        connection = dbapi.connect(
            address=HANA_CONFIG['address'],
            port=HANA_CONFIG['port'],
            user=HANA_CONFIG['user'],
            password=HANA_CONFIG['password'],
            encrypt=HANA_CONFIG['encrypt']
        )
        return connection
    except Exception as e:
        st.error(f"Error connecting to HANA: {str(e)}")
        return None

def save_data_to_cache(df_maintenance, df_equipments, metadata):
    """Save data to local cache"""
    try:
        # Save DataFrames
        if df_maintenance is not None:
            with open(MAINTENANCE_FILE, 'wb') as f:
                pickle.dump(df_maintenance, f)
        
        if df_equipments is not None:
            with open(EQUIPMENTS_FILE, 'wb') as f:
                pickle.dump(df_equipments, f)
        
        # Save metadata
        with open(METADATA_FILE, 'wb') as f:
            pickle.dump(metadata, f)
        
        # Don't show save message
        
    except Exception as e:
        st.warning(f"Could not save cache: {str(e)}")

def load_data_from_cache():
    """Load data from local cache"""
    try:
        # Check if files exist
        if not (MAINTENANCE_FILE.exists() and METADATA_FILE.exists()):
            return None, None, None
        
        # Load metadata first
        with open(METADATA_FILE, 'rb') as f:
            metadata = pickle.load(f)
        
        # Load maintenance data
        df_maintenance = None
        if MAINTENANCE_FILE.exists():
            with open(MAINTENANCE_FILE, 'rb') as f:
                df_maintenance = pickle.load(f)
        
        # Load equipment data
        df_equipments = None
        if EQUIPMENTS_FILE.exists():
            with open(EQUIPMENTS_FILE, 'rb') as f:
                df_equipments = pickle.load(f)
        
        return df_maintenance, df_equipments, metadata
        
    except Exception as e:
        st.warning(f"Error loading cache: {str(e)}")
        return None, None, None

def get_cache_info():
    """Get cache information"""
    info = {
        'exists': False,
        'maintenance_size': 0,
        'equipments_size': 0,
        'last_modified': None,
        'total_size_mb': 0
    }
    
    try:
        if METADATA_FILE.exists():
            with open(METADATA_FILE, 'rb') as f:
                metadata = pickle.load(f)
            
            info['exists'] = True
            info['maintenance_size'] = metadata.get('maintenance_count', 0)
            info['equipments_size'] = metadata.get('equipments_count', 0)
            info['last_modified'] = metadata.get('timestamp', 'Unknown')
            
            # Calculate total size
            total_size = 0
            for file_path in [MAINTENANCE_FILE, EQUIPMENTS_FILE, METADATA_FILE]:
                if file_path.exists():
                    total_size += file_path.stat().st_size
            
            info['total_size_mb'] = total_size / (1024 * 1024)
    
    except Exception:
        pass
    
    return info

def clear_cache():
    """Clear local cache"""
    try:
        for file_path in [MAINTENANCE_FILE, EQUIPMENTS_FILE, METADATA_FILE]:
            if file_path.exists():
                file_path.unlink()
        st.success("🗑️ Cache cleared successfully")
    except Exception as e:
        st.error(f"Error clearing cache: {str(e)}")
def load_maintenance_orders(load_all_records=False, max_records=MAX_RECORDS, date_from=None):
    """Load maintenance orders data with optimizations"""
    try:
        conn = get_hana_connection()
        if conn is None:
            return None
        
        # Build optimized query
        base_query = "SELECT * FROM MAINTENANCE_ORDERS"
        where_clause = ""
        
        # Add date filter if specified
        if date_from:
            where_clause = f" WHERE FECHAENTRADA >= '{date_from}'"
            # Temporary message that will be cleared
            filter_msg = st.empty()
            filter_msg.info(f"🎯 Filtering from {date_from} in database...")
        else:
            filter_msg = None
        
        # Temporary loading messages
        loading_msg = st.empty()
        warning_msg = st.empty()
        
        if load_all_records:
            # For full loads, use query without ORDER BY for better performance
            query = base_query + where_clause
            if date_from:
                loading_msg.info(f"🔄 Loading records from {date_from} (no sorting for faster speed)...")
            else:
                loading_msg.info(f"🔄 Loading ALL records (no sorting for faster speed)...")
            warning_msg.warning("⚠️ This may take 5-15 minutes depending on connection...")
        else:
            # For limited loads, keep ORDER BY
            if where_clause:
                query = f"{base_query}{where_clause} ORDER BY FECHAENTRADA DESC"
                if max_records:
                    # HANA uses different syntax depending on version
                    query = f"SELECT TOP {max_records} * FROM MAINTENANCE_ORDERS{where_clause} ORDER BY FECHAENTRADA DESC"
            else:
                query = f"SELECT TOP {max_records} * FROM MAINTENANCE_ORDERS ORDER BY FECHAENTRADA DESC"
            
            loading_msg.info(f"⏳ Loading {max_records:,} most recent records...")
        
        # Show progress
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        cursor = conn.cursor()
        
        # Execute query
        status_text.text("📡 Executing HANA query...")
        progress_bar.progress(10)
        
        cursor.execute(query)
        
        # Get column names
        status_text.text("📋 Getting data structure...")
        progress_bar.progress(20)
        
        columns = [desc[0] for desc in cursor.description]
        
        # For large loads, use fetchmany for better memory management
        status_text.text("📥 Downloading data...")
        progress_bar.progress(30)
        
        if load_all_records:
            # Load by chunks to manage memory
            all_data = []
            chunk_count = 0
            
            while True:
                chunk = cursor.fetchmany(CHUNK_SIZE)
                if not chunk:
                    break
                
                all_data.extend(chunk)
                chunk_count += 1
                
                # Update progress
                status_text.text(f"📥 Downloaded {len(all_data):,} records...")
                progress_bar.progress(min(30 + (chunk_count * 5), 80))
            
            data = all_data
        else:
            # For small loads, normal fetchall
            data = cursor.fetchall()
        
        # Close cursor
        cursor.close()
        
        status_text.text("🔄 Processing DataFrame...")
        progress_bar.progress(85)
        
        # Create DataFrame
        df = pd.DataFrame(data, columns=columns)
        
        # Apply column mapping
        df.columns = [MAINTENANCE_COLUMNS.get(col, col.lower()) for col in df.columns]
        
        status_text.text("📅 Converting dates...")
        progress_bar.progress(90)
        
        # Convert dates (only those that actually exist)
        date_columns = ['fecha_entrada', 'fecha_modificacion', 'fecha_inicio_extrema', 
                       'fecha_fin_extrema', 'fecha_no_ejecucion', 'fecha_notif_final', 
                       'fecha_cierre_tecnico']
        
        for col in date_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        
        # Convert numeric columns
        numeric_columns = ['cantidad_pedida', 'cantidad_entregada', 'priorimetro']
        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        progress_bar.progress(100)
        status_text.text("✅ Completed!")
        
        # Clear all temporary elements
        progress_bar.empty()
        status_text.empty()
        
        # Clear temporary loading messages
        if filter_msg:
            filter_msg.empty()
        loading_msg.empty()
        warning_msg.empty()
        
        # Don't show final message here - will be shown later
        
        return df
        
    except Exception as e:
        st.error(f"Error loading maintenance orders: {str(e)}")
        return None

def load_equipments():
    """Load equipment data"""
    try:
        conn = get_hana_connection()
        if conn is None:
            return None
        
        # Show temporary loading message
        loading_msg = st.empty()
        loading_msg.info("🔄 Loading equipment data...")
        
        query = "SELECT * FROM EQUIPMENT"
        
        cursor = conn.cursor()
        cursor.execute(query)
        
        data = cursor.fetchall()
        
        # Close cursor
        cursor.close()
        
        # Create DataFrame with known structure
        df = pd.DataFrame(data, columns=['equipo', 'ubicacion_tecnica', 'tipo_objeto', 
                                       'criticidad', 'denominacion'])
        
        # Clean data
        for col in df.columns:
            if df[col].dtype == 'object':
                df[col] = df[col].astype(str).str.strip()
        
        # Clear loading message and show final result
        loading_msg.empty()
        st.success(f"✅ Loaded {len(df):,} equipment")
        return df
        
    except Exception as e:
        st.error(f"Error loading equipment: {str(e)}")
        return None

def create_filters(df_maintenance, df_equipments):
    """Create interactive filters in sidebar"""
    st.sidebar.header("🔍 Filters")
    
    filters = {}
    
    # Date filter
    if 'fecha_entrada' in df_maintenance.columns:
        fecha_min = df_maintenance['fecha_entrada'].min()
        fecha_max = df_maintenance['fecha_entrada'].max()
        
        if pd.notna(fecha_min) and pd.notna(fecha_max):
            filters['fecha_range'] = st.sidebar.date_input(
                "Date Range",
                value=(fecha_min.date(), fecha_max.date()),
                min_value=fecha_min.date(),
                max_value=fecha_max.date()
            )
    
    # Company filter
    if 'nombre_sociedad' in df_maintenance.columns:
        sociedades = df_maintenance['nombre_sociedad'].dropna().unique()
        filters['sociedad'] = st.sidebar.multiselect(
            "Company",
            options=sorted(sociedades),
            default=[]
        )
    
    # Center filter
    if 'centro' in df_maintenance.columns:
        centros = df_maintenance['centro'].dropna().unique()
        filters['centro'] = st.sidebar.multiselect(
            "Center",
            options=sorted(centros),
            default=[]
        )
    
    # Order class filter
    if 'clase_orden' in df_maintenance.columns:
        clases_orden = df_maintenance['clase_orden'].dropna().unique()
        filters['clase_orden'] = st.sidebar.multiselect(
            "Order Class",
            options=sorted(clases_orden),
            default=[]
        )
    
    # Criticality filter (from equipment)
    if df_equipments is not None and 'criticidad' in df_equipments.columns:
        criticidades = df_equipments['criticidad'].dropna().unique()
        filters['criticidad'] = st.sidebar.multiselect(
            "Criticality",
            options=sorted(criticidades),
            default=[]
        )
    
    # Status filter
    if 'nombre_status_sistema' in df_maintenance.columns:
        status = df_maintenance['nombre_status_sistema'].dropna().unique()
        filters['status'] = st.sidebar.multiselect(
            "System Status",
            options=sorted(status),
            default=[]
        )
    
    return filters

def apply_filters(df_maintenance, df_equipments, filters):
    """Apply filters to data"""
    df_filtered = df_maintenance.copy()
    
    # Apply date filter
    if 'fecha_range' in filters and len(filters['fecha_range']) == 2:
        start_date, end_date = filters['fecha_range']
        df_filtered = df_filtered[
            (df_filtered['fecha_entrada'].dt.date >= start_date) &
            (df_filtered['fecha_entrada'].dt.date <= end_date)
        ]
    
    # Apply text filters
    text_filters = ['sociedad', 'centro', 'clase_orden', 'status']
    column_mapping = {
        'sociedad': 'nombre_sociedad',
        'centro': 'centro',
        'clase_orden': 'clase_orden',
        'status': 'nombre_status_sistema'
    }
    
    for filter_name in text_filters:
        if filter_name in filters and filters[filter_name]:
            col_name = column_mapping[filter_name]
            if col_name in df_filtered.columns:
                df_filtered = df_filtered[df_filtered[col_name].isin(filters[filter_name])]
    
    # Apply criticality filter (join with equipment)
    if 'criticidad' in filters and filters['criticidad'] and df_equipments is not None:
        equipos_criticidad = df_equipments[
            df_equipments['criticidad'].isin(filters['criticidad'])
        ]['equipo'].unique()
        df_filtered = df_filtered[df_filtered['equipo'].isin(equipos_criticidad)]
    
    return df_filtered

def create_kpi_cards(df_maintenance, df_equipments):
    """Create KPI cards"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_orders = len(df_maintenance)
        st.metric("Total Orders", f"{total_orders:,}")
    
    with col2:
        if df_equipments is not None:
            total_equipments = len(df_equipments)
            st.metric("Total Equipment", f"{total_equipments:,}")
        else:
            st.metric("Total Equipment", "N/A")
    
    with col3:
        if 'nombre_status_sistema' in df_maintenance.columns:
            open_orders = len(df_maintenance[
                ~df_maintenance['nombre_status_sistema'].str.contains('CERR', case=False, na=False)
            ])
            st.metric("Open Orders", f"{open_orders:,}")
        else:
            st.metric("Open Orders", "N/A")
    
    with col4:
        if 'fecha_entrada' in df_maintenance.columns:
            last_30_days = df_maintenance[
                df_maintenance['fecha_entrada'] >= (datetime.now() - timedelta(days=30))
            ]
            st.metric("Orders (30 days)", f"{len(last_30_days):,}")
        else:
            st.metric("Orders (30 days)", "N/A")

def create_charts(df_maintenance, df_equipments):
    """Create analytical charts"""
    
    # Orders by month chart
    if 'fecha_entrada' in df_maintenance.columns:
        st.subheader("📈 Orders by Month")
        
        df_monthly = df_maintenance.copy()
        df_monthly['mes'] = df_monthly['fecha_entrada'].dt.to_period('M')
        monthly_counts = df_monthly.groupby('mes').size().reset_index(name='cantidad')
        monthly_counts['mes'] = monthly_counts['mes'].astype(str)
        
        fig_monthly = px.line(
            monthly_counts, 
            x='mes', 
            y='cantidad',
            title="Monthly Evolution of Maintenance Orders",
            markers=True
        )
        fig_monthly.update_layout(xaxis_title="Month", yaxis_title="Number of Orders")
        st.plotly_chart(fig_monthly, use_container_width=True)
    
    # Charts in two columns
    col1, col2 = st.columns(2)
    
    with col1:
        # Orders by class chart
        if 'clase_orden' in df_maintenance.columns:
            st.subheader("🔧 Orders by Class")
            
            clase_counts = df_maintenance['clase_orden'].value_counts().head(10)
            
            fig_clase = px.bar(
                x=clase_counts.index,
                y=clase_counts.values,
                title="Top 10 Order Classes",
                labels={'x': 'Order Class', 'y': 'Quantity'}
            )
            fig_clase.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig_clase, use_container_width=True)
    
    with col2:
        # Orders by status chart
        if 'nombre_status_sistema' in df_maintenance.columns:
            st.subheader("📊 Orders by Status")
            
            status_counts = df_maintenance['nombre_status_sistema'].value_counts().head(10)
            
            fig_status = px.pie(
                values=status_counts.values,
                names=status_counts.index,
                title="Distribution by System Status"
            )
            st.plotly_chart(fig_status, use_container_width=True)
    
    # Equipment criticality chart
    if df_equipments is not None and 'criticidad' in df_equipments.columns:
        col3, col4 = st.columns(2)
        
        with col3:
            st.subheader("⚠️ Equipment Criticality")
            
            criticidad_counts = df_equipments['criticidad'].value_counts()
            
            fig_criticidad = px.bar(
                x=criticidad_counts.index,
                y=criticidad_counts.values,
                title="Equipment Criticality Distribution",
                labels={'x': 'Criticality', 'y': 'Number of Equipment'},
                color=criticidad_counts.values,
                color_continuous_scale='Reds'
            )
            st.plotly_chart(fig_criticidad, use_container_width=True)
        
        with col4:
            # Resolution time analysis
            if 'fecha_entrada' in df_maintenance.columns and 'fecha_cierre_tecnico' in df_maintenance.columns:
                st.subheader("⏱️ Resolution Time")
                
                df_tiempo = df_maintenance.dropna(subset=['fecha_entrada', 'fecha_cierre_tecnico'])
                df_tiempo['tiempo_resolucion'] = (
                    df_tiempo['fecha_cierre_tecnico'] - df_tiempo['fecha_entrada']
                ).dt.days
                
                if len(df_tiempo) > 0:
                    fig_tiempo = px.histogram(
                        df_tiempo,
                        x='tiempo_resolucion',
                        nbins=30,
                        title="Resolution Time Distribution (days)",
                        labels={'tiempo_resolucion': 'Days', 'count': 'Number of Orders'}
                    )
                    st.plotly_chart(fig_tiempo, use_container_width=True)

def show_data_info(df_maintenance, df_equipments):
    """Show detailed information about loaded data in sidebar"""
    st.sidebar.markdown("---")
    st.sidebar.subheader("📊 Data Information")
    
    if df_maintenance is not None:
        st.sidebar.metric("Total Orders", f"{len(df_maintenance):,}")
        
        # Date range
        if 'fecha_entrada' in df_maintenance.columns:
            fecha_min = df_maintenance['fecha_entrada'].min()
            fecha_max = df_maintenance['fecha_entrada'].max()
            if pd.notna(fecha_min) and pd.notna(fecha_max):
                st.sidebar.write(f"**From:** {fecha_min.strftime('%Y-%m-%d')}")
                st.sidebar.write(f"**To:** {fecha_max.strftime('%Y-%m-%d')}")
        
        # Memory used (approximate)
        memory_mb = df_maintenance.memory_usage(deep=True).sum() / 1024 / 1024
        st.sidebar.metric("Memory", f"{memory_mb:.1f} MB")
    
    if df_equipments is not None:
        st.sidebar.metric("Total Equipment", f"{len(df_equipments):,}")
    
    # Last update
    if 'last_update' in st.session_state:
        st.sidebar.write(f"**Last updated:** {st.session_state.last_update}")
    
    st.sidebar.markdown("---")

def create_data_tables(df_maintenance, df_equipments):
    """Create data tables"""
    st.subheader("📋 Detailed Data")
    
    tab1, tab2 = st.tabs(["Maintenance Orders", "Equipment"])
    
    with tab1:
        st.dataframe(
            df_maintenance.head(100),  # Show only first 100 records
            use_container_width=True,
            height=400
        )
        
        st.info(f"Showing first 100 records of {len(df_maintenance)} total orders")
    
    with tab2:
        if df_equipments is not None:
            st.dataframe(
                df_equipments.head(100),
                use_container_width=True,
                height=400
            )
            
            st.info(f"Showing first 100 records of {len(df_equipments)} total equipment")
        else:
            st.warning("Could not load equipment data")

def main():
    """Main function"""
    st.title("🔧 Maintenance Dashboard - TERNIUM")
    
    # Main navigation - Hide "AI Assistant" and "Data Science" tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Dashboard", "🤖 Universal Chat", "🧠 AI Analysis", "🚀 Advanced AI Chat"])
    
    with tab1:
        dashboard_main()
    
    with tab2:
        if UNIVERSAL_CHAT_AVAILABLE:
            create_universal_chat_interface()
        else:
            st.error("❌ Universal Chat module not available. Verify that the chat_universal.py file is present.")
            st.info("💡 To enable Universal Chat, make sure that:")
            st.markdown("""
            - The `chat_universal.py` file is in the same directory
            - The `chat.py` and `chat_kpi.py` modules are available
            - SAP Generative AI Hub dependencies are installed
            - Maintenance data is loaded in the Dashboard tab
            """)
    
    with tab3:
        if ADVANCED_AI_CHAT_AVAILABLE:
            create_advanced_chat_interface()
        else:
            st.error("❌ Advanced AI Chat module not available. Verify that the chat_advanced_ai.py file is present.")
            st.info("💡 To enable Advanced AI Chat, make sure that:")
            st.markdown("""
            - The `chat_advanced_ai.py` file is in the same directory
            - Machine Learning libraries are installed (`pip install scikit-learn`)
            - SAP Generative AI Hub dependencies are installed
            - Maintenance data is loaded in the Dashboard tab
            
            **Included features:**
            - 🧠 Intelligent analysis with generative AI
            - 📊 Automatic clustering of maintenance patterns
            - 🔍 Advanced component and failure analysis
            - ⚠️ Anomaly detection with Machine Learning
            - 🎯 Data and component-based recommendations
            - 🔮 Predictive insights for optimization
            """)
    
    with tab4:
        if OPTIMIZED_DATA_SCIENCE_AVAILABLE:
            create_optimized_data_science_interface()
        else:
            st.error("❌ Optimized Analysis module not available. Verify that the chat_data_science_optimized.py file is present.")
            st.info("💡 **NEW! Optimized Analysis** - The solution you were looking for:")
            st.markdown("""
            **🚀 COMPLETE ANALYSIS IN A SINGLE QUERY**
            
            **What makes this module different?**
            - ⚡ **Speed**: Complete analysis in seconds (not minutes)
            - 🎯 **All-in-one**: Chat + KPI + Data Science combined
            - 🤖 **Intelligent AI**: Contextual responses with real data
            - 📊 **Automatic charts**: Visualizations generated instantly
            - 💡 **Recommendations**: Specific actions based on your data
            
            **Included features:**
            - 🔍 **Pattern Analysis** - Automatic trends and distributions
            - 📊 **Fast Clustering** - Intelligent order segmentation
            - ⚠️ **Anomaly Detection** - Critical case identification
            - 📈 **Dynamic KPIs** - Real-time calculated metrics
            - 📊 **Automatic Charts** - Contextual visualizations
            - 🤖 **Generative AI** - Insights with SAP Generative AI Hub
            - 💬 **Intelligent Chat** - Natural conversation with your data
            
            **To enable:**
            - The `chat_data_science_optimized.py` file is in the same directory
            - Basic libraries are installed (`pip install scikit-learn`)
            - Maintenance data is loaded in the Dashboard tab
            
            **Try it! It's the evolution of maintenance data analysis** 🚀
            """)

def dashboard_main():
    """Main dashboard function"""
    # Cache information
    cache_info = get_cache_info()
    
    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")
    
    # Cache information in sidebar
    if cache_info['exists']:
        st.sidebar.success("💾 **Cached data available**")
        st.sidebar.write(f"📊 Orders: {cache_info['maintenance_size']:,}")
        st.sidebar.write(f"🔧 Equipment: {cache_info['equipments_size']:,}")
        st.sidebar.write(f"📅 Updated: {cache_info['last_modified']}")
        st.sidebar.write(f"💽 Size: {cache_info['total_size_mb']:.1f} MB")
        
        # Cache buttons
        col_cache1, col_cache2 = st.sidebar.columns([1, 1])
        with col_cache1:
            load_from_cache = st.button("📂 Load Cache", help="Instant load from local files")
        with col_cache2:
            clear_cache_btn = st.button("🗑️ Clear", help="Delete cache files")
        
        if clear_cache_btn:
            clear_cache()
            st.rerun()
    else:
        st.sidebar.info("💾 No cached data")
        load_from_cache = False
    
    st.sidebar.markdown("---")
    
    # Refresh button and load configuration
    col1, col2 = st.sidebar.columns([1, 1])
    
    with col1:
        refresh_data = st.button("🔄 Update Data", type="primary")
    
    with col2:
        load_all = st.checkbox("Load all", value=ENABLE_FULL_LOAD, 
                              help="⚠️ Load all may take 5-15 minutes")
    
    # Additional configuration
    st.sidebar.subheader("🎯 Filter Options")
    
    # Option to filter by date from start
    filter_by_date = st.sidebar.checkbox(
        "Filter by date from DB", 
        value=False,
        help="Apply date filter in SQL query for faster loading"
    )
    
    if filter_by_date:
        date_from = st.sidebar.date_input(
            "From date",
            value=datetime.now().date() - timedelta(days=365),  # Last year by default
            help="Only load orders from this date"
        )
    else:
        date_from = None
    
    if not load_all:
        max_records = st.sidebar.selectbox(
            "Maximum records",
            options=[10000, 25000, 50000, 100000, 200000],
            index=3,  # 100000 by default
            help="Select how many records to load for quick tests"
        )
    else:
        max_records = MAX_RECORDS
    
    # Show current configuration
    if load_all:
        st.sidebar.warning("📊 Mode: Full load (~1.5M records)\n⏳ Estimated time: 5-15 minutes")
    else:
        st.sidebar.info(f"📊 Mode: Limited load ({max_records:,} records)\n⏳ Estimated time: 30-60 seconds")
    
    st.markdown("---")
    
    # Initialize session state for data
    if 'df_maintenance' not in st.session_state:
        st.session_state.df_maintenance = None
    if 'df_equipments' not in st.session_state:
        st.session_state.df_equipments = None
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    
    # Load from cache if requested
    if load_from_cache:
        with st.spinner("📂 Loading data from local cache..."):
            df_maintenance, df_equipments, metadata = load_data_from_cache()
            
            if df_maintenance is not None:
                st.session_state.df_maintenance = df_maintenance
                st.session_state.df_equipments = df_equipments
                st.session_state.data_loaded = True
                st.session_state.last_update = metadata.get('timestamp', 'Unknown')
                
                st.success(f"⚡ Data loaded from cache: {len(df_maintenance):,} orders")
            else:
                st.error("❌ Could not load data from cache")
    
    # Load data only if refresh is pressed or first time
    elif refresh_data or not st.session_state.data_loaded:
        # Clear previous data
        st.session_state.df_maintenance = None
        st.session_state.df_equipments = None
        
        # Show loading indicator
        with st.spinner("Connecting to HANA Cloud and loading data..."):
            # Estimate loading time
            if load_all:
                st.warning("⏳ Full load started. This process may take 5-15 minutes...")
                st.info("💡 **Tip**: Meanwhile, you can prepare a coffee ☕")
            else:
                st.info(f"⏳ Loading {max_records:,} most recent records...")
            
            # Load data
            st.session_state.df_maintenance = load_maintenance_orders(
                load_all_records=load_all, 
                max_records=max_records,
                date_from=date_from
            )
            st.session_state.df_equipments = load_equipments()
        
        # Mark as loaded and save to cache
        if st.session_state.df_maintenance is not None:
            st.session_state.data_loaded = True
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.session_state.last_update = timestamp
            
            # Save to cache
            metadata = {
                'timestamp': timestamp,
                'maintenance_count': len(st.session_state.df_maintenance),
                'equipments_count': len(st.session_state.df_equipments) if st.session_state.df_equipments is not None else 0,
                'load_all_records': load_all,
                'max_records': max_records,
                'date_from': str(date_from) if date_from else None
            }
            
            save_data_to_cache(
                st.session_state.df_maintenance, 
                st.session_state.df_equipments, 
                metadata
            )
        else:
            st.session_state.data_loaded = False
    
    # Check if data is available
    if not st.session_state.data_loaded or st.session_state.df_maintenance is None:
        st.warning("⚠️ No data loaded.")
        
        if cache_info['exists']:
            st.info("💡 **You have cached data**: Press 'Load Cache' for instant loading")
        else:
            st.info("💡 **First time**: Press 'Update Data' to load from HANA")
        
        st.info("🚀 **Recommendation**: For first load, try with date filter (last year) for faster speed")
        st.stop()
    
    # Get data from session state
    df_maintenance = st.session_state.df_maintenance
    df_equipments = st.session_state.df_equipments
    
    # Don't show data loaded messages here - will be shown later with filters
    
    # Show additional information in sidebar
    show_data_info(df_maintenance, df_equipments)
    
    # Create filters
    filters = create_filters(df_maintenance, df_equipments)
    
    # Apply filters
    df_filtered = apply_filters(df_maintenance, df_equipments, filters)
    
    # Show final information with green indicators
    st.success(f"📊 Showing {len(df_filtered):,} of {len(df_maintenance):,} orders (filters applied)")
    if df_equipments is not None:
        st.success(f"✅ Loaded {len(df_equipments):,} equipment")
    
    # KPIs
    create_kpi_cards(df_filtered, df_equipments)
    
    st.markdown("---")
    
    # Analytical charts
    create_charts(df_filtered, df_equipments)
    
    st.markdown("---")
    
    # Data tables
    create_data_tables(df_filtered, df_equipments)

if __name__ == "__main__":
    main()
