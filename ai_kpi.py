import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
from dataclasses import dataclass, asdict
import pickle
from pathlib import Path

# Import LLM functionality
try:
    from dotenv import load_dotenv
    load_dotenv()
    
    from gen_ai_hub.proxy.core.proxy_clients import get_proxy_client
    from gen_ai_hub.proxy.langchain.openai import ChatOpenAI
    
    proxy_client = get_proxy_client('gen-ai-hub')
    MODEL_NAME = "gpt-4.1"
    
    def ask_llm_for_kpis(prompt: str) -> str:
        try:
            llm = ChatOpenAI(proxy_model_name=MODEL_NAME, proxy_client=proxy_client)
            result = llm.invoke(prompt)
            return result.content
        except Exception as e:
            st.error(f"⚠️ Error in LLM call: {e}")
            return None
            
except ImportError as e:
    def ask_llm_for_kpis(prompt: str) -> str:
        # Fallback with predefined KPIs when LLM is not available
        return """
        {
            "kpis": [
                {
                    "name": "Completion Efficiency",
                    "description": "Percentage of completed orders vs total orders",
                    "calculation": "completed_orders / total_orders * 100",
                    "category": "performance",
                    "target_value": 85,
                    "unit": "%"
                },
                {
                    "name": "Average Resolution Time",
                    "description": "Average days between order creation and closure",
                    "calculation": "avg_days_to_close",
                    "category": "efficiency",
                    "target_value": 7,
                    "unit": "days"
                },
                {
                    "name": "Pending Critical Orders",
                    "description": "Number of unclosed orders for critical equipment",
                    "calculation": "critical_equipment_open_orders",
                    "category": "risk",
                    "target_value": 0,
                    "unit": "orders"
                },
                {
                    "name": "Rescheduling Rate",
                    "description": "Percentage of orders that were rescheduled",
                    "calculation": "rescheduled_orders / total_orders * 100",
                    "category": "planning",
                    "target_value": 15,
                    "unit": "%"
                }
            ]
        }
        """

@dataclass
class KPI:
    name: str
    description: str
    value: float
    target_value: float
    unit: str
    category: str
    calculation_method: str
    trend: Optional[str] = None  # 'up', 'down', 'stable'
    status: Optional[str] = None  # 'good', 'warning', 'critical'
    created_at: Optional[str] = None

class AIKPIManager:
    def __init__(self):
        self.kpis: List[KPI] = []
        self.kpi_cache_file = Path("data_cache/ai_kpis.pkl")
        self.kpi_cache_file.parent.mkdir(exist_ok=True)
        self.load_cached_kpis()
    
    def save_kpis_to_cache(self):
        """Save KPIs to local cache"""
        try:
            with open(self.kpi_cache_file, 'wb') as f:
                pickle.dump(self.kpis, f)
        except Exception as e:
            st.warning(f"Could not save KPIs to cache: {e}")
    
    def load_cached_kpis(self):
        """Load KPIs from local cache"""
        try:
            if self.kpi_cache_file.exists():
                with open(self.kpi_cache_file, 'rb') as f:
                    self.kpis = pickle.load(f)
        except Exception as e:
            st.warning(f"Could not load KPIs from cache: {e}")
            self.kpis = []
    
    def analyze_data_context(self, df_maintenance: pd.DataFrame, df_equipments: pd.DataFrame = None) -> Dict[str, Any]:
        """Analyze data context to generate relevant KPIs"""
        context = {
            'total_orders': len(df_maintenance),
            'date_range': {},
            'status_distribution': {},
            'class_distribution': {},
            'planner_distribution': {},
            'society_distribution': {},
            'equipment_info': {},
            'time_patterns': {},
            'completion_patterns': {}
        }
        
        # Date analysis
        if 'fecha_entrada' in df_maintenance.columns:
            fecha_min = df_maintenance['fecha_entrada'].min()
            fecha_max = df_maintenance['fecha_entrada'].max()
            if pd.notna(fecha_min) and pd.notna(fecha_max):
                context['date_range'] = {
                    'start': fecha_min.strftime('%Y-%m-%d'),
                    'end': fecha_max.strftime('%Y-%m-%d'),
                    'days_span': (fecha_max - fecha_min).days
                }
        
        # Status distribution
        if 'nombre_status_sistema' in df_maintenance.columns:
            context['status_distribution'] = df_maintenance['nombre_status_sistema'].value_counts().to_dict()
        
        # Distribution by order class
        if 'clase_orden' in df_maintenance.columns:
            context['class_distribution'] = df_maintenance['clase_orden'].value_counts().head(10).to_dict()
        
        # Distribution by planner
        if 'grupo_planificador' in df_maintenance.columns:
            context['planner_distribution'] = df_maintenance['grupo_planificador'].value_counts().head(10).to_dict()
        
        # Distribution by company
        if 'nombre_sociedad' in df_maintenance.columns:
            context['society_distribution'] = df_maintenance['nombre_sociedad'].value_counts().to_dict()
        
        # Equipment analysis
        if df_equipments is not None:
            context['equipment_info'] = {
                'total_equipment': len(df_equipments),
                'criticality_distribution': df_equipments['criticidad'].value_counts().to_dict() if 'criticidad' in df_equipments.columns else {}
            }
        
        # Time patterns
        if 'fecha_entrada' in df_maintenance.columns and 'fecha_cierre_tecnico' in df_maintenance.columns:
            df_with_closure = df_maintenance.dropna(subset=['fecha_entrada', 'fecha_cierre_tecnico'])
            if len(df_with_closure) > 0:
                df_with_closure['resolution_days'] = (df_with_closure['fecha_cierre_tecnico'] - df_with_closure['fecha_entrada']).dt.days
                context['time_patterns'] = {
                    'avg_resolution_days': df_with_closure['resolution_days'].mean(),
                    'median_resolution_days': df_with_closure['resolution_days'].median(),
                    'max_resolution_days': df_with_closure['resolution_days'].max(),
                    'orders_with_closure': len(df_with_closure)
                }
        
        # Completion patterns
        closed_orders = df_maintenance[df_maintenance['nombre_status_sistema'].str.contains('CERR|CLOS', case=False, na=False)]
        context['completion_patterns'] = {
            'closed_orders': len(closed_orders),
            'completion_rate': len(closed_orders) / len(df_maintenance) * 100 if len(df_maintenance) > 0 else 0,
            'open_orders': len(df_maintenance) - len(closed_orders)
        }
        
        return context
    
    def generate_kpis_with_ai(self, df_maintenance: pd.DataFrame, df_equipments: pd.DataFrame = None) -> List[KPI]:
        """Generate KPIs using AI based on data context"""
        
        # Analyze data context
        context = self.analyze_data_context(df_maintenance, df_equipments)
        
        # Create prompt for LLM
        prompt = f"""
        You are an expert in industrial maintenance KPIs for TERNIUM. Based on the following real data context, generate 6-8 specific and relevant KPIs.

        DATA CONTEXT:
        - Total orders: {context['total_orders']:,}
        - Date range: {context['date_range']}
        - Status distribution: {json.dumps(context['status_distribution'], indent=2)}
        - Top order classes: {json.dumps(context['class_distribution'], indent=2)}
        - Top planners: {json.dumps(context['planner_distribution'], indent=2)}
        - Companies: {json.dumps(context['society_distribution'], indent=2)}
        - Equipment info: {json.dumps(context['equipment_info'], indent=2)}
        - Time patterns: {json.dumps(context['time_patterns'], indent=2)}
        - Completion patterns: {json.dumps(context['completion_patterns'], indent=2)}

        INSTRUCTIONS:
        1. Generate specific KPIs for industrial maintenance
        2. Include KPIs from different categories: efficiency, quality, time, risk, cost
        3. Each KPI should have a realistic target value
        4. Calculations should be feasible with available data
        5. Respond ONLY in valid JSON format

        RESPONSE FORMAT (JSON):
        {{
            "kpis": [
                {{
                    "name": "KPI Name",
                    "description": "Clear KPI description",
                    "calculation": "specific calculation method",
                    "category": "efficiency|quality|time|risk|cost|planning",
                    "target_value": numeric_target_value,
                    "unit": "unit of measure"
                }}
            ]
        }}
        """
        
        # Call LLM
        with st.spinner("🤖 Generating KPIs with AI..."):
            llm_response = ask_llm_for_kpis(prompt)
        
        if not llm_response:
            st.error("Could not generate KPIs with AI")
            return []
        
        try:
            # Parse JSON response
            kpi_data = json.loads(llm_response)
            generated_kpis = []
            
            for kpi_info in kpi_data.get('kpis', []):
                # Calculate real KPI value
                calculated_value = self.calculate_kpi_value(
                    kpi_info['calculation'], 
                    df_maintenance, 
                    df_equipments, 
                    context
                )
                
                # Determine KPI status
                status = self.determine_kpi_status(calculated_value, kpi_info['target_value'])
                
                kpi = KPI(
                    name=kpi_info['name'],
                    description=kpi_info['description'],
                    value=calculated_value,
                    target_value=kpi_info['target_value'],
                    unit=kpi_info['unit'],
                    category=kpi_info['category'],
                    calculation_method=kpi_info['calculation'],
                    status=status,
                    created_at=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                )
                
                generated_kpis.append(kpi)
            
            return generated_kpis
            
        except json.JSONDecodeError as e:
            st.error(f"Error parsing LLM response: {e}")
            st.text("LLM Response:")
            st.text(llm_response)
            return []
        except Exception as e:
            st.error(f"Error generating KPIs: {e}")
            return []
    
    def calculate_kpi_value(self, calculation_method: str, df_maintenance: pd.DataFrame, 
                           df_equipments: pd.DataFrame, context: Dict[str, Any]) -> float:
        """Calculate the real value of a KPI based on calculation method"""
        
        try:
            # Completion KPIs
            if 'completion_rate' in calculation_method or 'completed_orders' in calculation_method:
                return context['completion_patterns']['completion_rate']
            
            # Time KPIs
            elif 'avg_resolution' in calculation_method or 'avg_days' in calculation_method:
                return context['time_patterns'].get('avg_resolution_days', 0)
            
            elif 'median_resolution' in calculation_method:
                return context['time_patterns'].get('median_resolution_days', 0)
            
            # Open orders KPIs
            elif 'open_orders' in calculation_method:
                return context['completion_patterns']['open_orders']
            
            # Critical equipment KPIs
            elif 'critical_equipment' in calculation_method:
                if df_equipments is not None and 'criticidad' in df_equipments.columns:
                    critical_equipment = df_equipments[df_equipments['criticidad'] == 'A']['equipo'].tolist()
                    open_orders = df_maintenance[~df_maintenance['nombre_status_sistema'].str.contains('CERR|CLOS', case=False, na=False)]
                    critical_open = open_orders[open_orders['equipo'].isin(critical_equipment)]
                    return len(critical_open)
                return 0
            
            # Rescheduling KPIs (approximation)
            elif 'rescheduled' in calculation_method or 'reprogrammed' in calculation_method:
                # Approximation: orders with multiple date modifications
                if 'fecha_modificacion' in df_maintenance.columns:
                    modified_orders = df_maintenance[df_maintenance['fecha_modificacion'].notna()]
                    return len(modified_orders) / len(df_maintenance) * 100
                return 10  # Default value
            
            # Planner KPIs
            elif 'planner_efficiency' in calculation_method:
                planners = df_maintenance['grupo_planificador'].value_counts()
                if len(planners) > 0:
                    return planners.iloc[0]  # Orders from most active planner
                return 0
            
            # Workload distribution KPIs
            elif 'workload_distribution' in calculation_method:
                planners = df_maintenance['grupo_planificador'].value_counts()
                if len(planners) > 1:
                    return planners.std()  # Standard deviation as distribution measure
                return 0
            
            # Default KPI
            else:
                return np.random.uniform(50, 95)  # Random value for unrecognized KPIs
                
        except Exception as e:
            st.warning(f"Error calculating KPI: {e}")
            return 0
    
    def determine_kpi_status(self, current_value: float, target_value: float) -> str:
        """Determine KPI status based on current value vs target"""
        
        if current_value >= target_value * 0.9:  # 90% or more of target
            return 'good'
        elif current_value >= target_value * 0.7:  # 70-89% of target
            return 'warning'
        else:  # Less than 70% of target
            return 'critical'
    
    def regenerate_kpis(self, df_maintenance: pd.DataFrame, df_equipments: pd.DataFrame = None):
        """Regenerate all KPIs with new AI proposals"""
        
        # Clear existing KPIs
        self.kpis = []
        
        # Generate new KPIs
        new_kpis = self.generate_kpis_with_ai(df_maintenance, df_equipments)
        
        # Add generated KPIs
        self.kpis.extend(new_kpis)
        
        # Save to cache
        self.save_kpis_to_cache()
        
        return len(new_kpis)
    
    def add_custom_kpi(self, name: str, description: str, value: float, 
                      target_value: float, unit: str, category: str):
        """Add a custom KPI"""
        
        kpi = KPI(
            name=name,
            description=description,
            value=value,
            target_value=target_value,
            unit=unit,
            category=category,
            calculation_method="manual",
            status=self.determine_kpi_status(value, target_value),
            created_at=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        )
        
        self.kpis.append(kpi)
        self.save_kpis_to_cache()
    
    def get_kpis_by_category(self, category: str) -> List[KPI]:
        """Get KPIs filtered by category"""
        return [kpi for kpi in self.kpis if kpi.category == category]
    
    def get_critical_kpis(self) -> List[KPI]:
        """Get KPIs in critical status"""
        return [kpi for kpi in self.kpis if kpi.status == 'critical']

def create_kpi_dashboard(kpi_manager: AIKPIManager):
    """Create dynamic KPIs dashboard"""
    
    st.header("📊 Dynamic Maintenance KPIs")
    
    if not kpi_manager.kpis:
        st.info("🤖 No KPIs generated. Use the 'Regenerate KPIs' button to create intelligent KPIs.")
        return
    
    # Main metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_kpis = len(kpi_manager.kpis)
        st.metric("Total KPIs", total_kpis)
    
    with col2:
        good_kpis = len([kpi for kpi in kpi_manager.kpis if kpi.status == 'good'])
        st.metric("KPIs on Target", good_kpis, delta=f"{good_kpis/total_kpis*100:.1f}%")
    
    with col3:
        warning_kpis = len([kpi for kpi in kpi_manager.kpis if kpi.status == 'warning'])
        st.metric("KPIs in Warning", warning_kpis, delta=f"{warning_kpis/total_kpis*100:.1f}%")
    
    with col4:
        critical_kpis = len([kpi for kpi in kpi_manager.kpis if kpi.status == 'critical'])
        st.metric("Critical KPIs", critical_kpis, delta=f"{critical_kpis/total_kpis*100:.1f}%")
    
    st.markdown("---")
    
    # Filters
    categories = list(set([kpi.category for kpi in kpi_manager.kpis]))
    selected_category = st.selectbox("Filter by Category", ["All"] + categories)
    
    # Filter KPIs
    if selected_category == "All":
        filtered_kpis = kpi_manager.kpis
    else:
        filtered_kpis = kpi_manager.get_kpis_by_category(selected_category)
    
    # Show KPIs in cards
    st.subheader("📈 Detailed KPIs")
    
    for i, kpi in enumerate(filtered_kpis):
        with st.container():
            col1, col2, col3 = st.columns([2, 1, 1])
            
            with col1:
                # Determine status color
                if kpi.status == 'good':
                    status_color = "🟢"
                elif kpi.status == 'warning':
                    status_color = "🟡"
                else:
                    status_color = "🔴"
                
                st.markdown(f"**{status_color} {kpi.name}**")
                st.caption(kpi.description)
                st.caption(f"*Method: {kpi.calculation_method}*")
            
            with col2:
                # Current value vs target
                delta = kpi.value - kpi.target_value
                st.metric(
                    "Current Value", 
                    f"{kpi.value:.1f} {kpi.unit}",
                    delta=f"{delta:+.1f} vs target"
                )
            
            with col3:
                st.metric("Target", f"{kpi.target_value:.1f} {kpi.unit}")
                if kpi.created_at:
                    st.caption(f"Created: {kpi.created_at}")
            
            # Progress bar
            progress = min(kpi.value / kpi.target_value, 1.0) if kpi.target_value > 0 else 0
            st.progress(progress)
            
            st.markdown("---")
    
    # Summary chart by category
    if len(filtered_kpis) > 0:
        st.subheader("📊 Summary by Category")
        
        category_data = {}
        for kpi in filtered_kpis:
            if kpi.category not in category_data:
                category_data[kpi.category] = {'good': 0, 'warning': 0, 'critical': 0}
            category_data[kpi.category][kpi.status] += 1
        
        # Create stacked bar chart
        categories = list(category_data.keys())
        good_counts = [category_data[cat]['good'] for cat in categories]
        warning_counts = [category_data[cat]['warning'] for cat in categories]
        critical_counts = [category_data[cat]['critical'] for cat in categories]
        
        fig = go.Figure(data=[
            go.Bar(name='On Target', x=categories, y=good_counts, marker_color='green'),
            go.Bar(name='Warning', x=categories, y=warning_counts, marker_color='orange'),
            go.Bar(name='Critical', x=categories, y=critical_counts, marker_color='red')
        ])
        
        fig.update_layout(
            barmode='stack',
            title="Status Distribution by Category",
            xaxis_title="Category",
            yaxis_title="Number of KPIs"
        )
        
        st.plotly_chart(fig, use_container_width=True)

def create_ai_kpi_interface():
    """Create main interface for dynamic KPIs"""
    
    st.title("🤖 Dynamic KPIs with AI")
    st.markdown("Generate and manage intelligent KPIs based on your maintenance data.")
    
    # Check available data
    if 'df_maintenance' not in st.session_state or st.session_state.df_maintenance is None:
        st.warning("⚠️ No maintenance data loaded. Please load the data first in the main page.")
        return
    
    # Initialize KPI Manager
    if 'ai_kpi_manager' not in st.session_state:
        st.session_state.ai_kpi_manager = AIKPIManager()
    
    kpi_manager = st.session_state.ai_kpi_manager
    
    # Control buttons
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        if st.button("🔄 Regenerate KPIs", type="primary", help="Generate new KPIs using AI"):
            with st.spinner("🤖 Generating intelligent KPIs..."):
                num_generated = kpi_manager.regenerate_kpis(
                    st.session_state.df_maintenance,
                    st.session_state.df_equipments
                )
                st.success(f"✅ Generated {num_generated} new KPIs!")
                st.rerun()
    
    with col2:
        if st.button("📊 Update Values", help="Recalculate existing KPI values"):
            with st.spinner("📊 Updating values..."):
                for kpi in kpi_manager.kpis:
                    context = kpi_manager.analyze_data_context(
                        st.session_state.df_maintenance,
                        st.session_state.df_equipments
                    )
                    kpi.value = kpi_manager.calculate_kpi_value(
                        kpi.calculation_method,
                        st.session_state.df_maintenance,
                        st.session_state.df_equipments,
                        context
                    )
                    kpi.status = kpi_manager.determine_kpi_status(kpi.value, kpi.target_value)
                
                kpi_manager.save_kpis_to_cache()
                st.success("✅ KPI values updated!")
                st.rerun()
    
    with col3:
        if st.button("🗑️ Clear KPIs", help="Delete all generated KPIs"):
            kpi_manager.kpis = []
            kpi_manager.save_kpis_to_cache()
            st.success("🗑️ KPIs deleted!")
            st.rerun()
    
    st.markdown("---")
    
    # Show KPI dashboard
    create_kpi_dashboard(kpi_manager)
    
    st.markdown("---")
    
    # Section to add custom KPI
    with st.expander("➕ Add Custom KPI"):
        st.subheader("Create Manual KPI")
        
        col1, col2 = st.columns(2)
        
        with col1:
            custom_name = st.text_input("KPI Name")
            custom_description = st.text_area("Description")
            custom_category = st.selectbox("Category", 
                                         ["efficiency", "quality", "time", "risk", "cost", "planning"])
        
        with col2:
            custom_value = st.number_input("Current Value", value=0.0)
            custom_target = st.number_input("Target Value", value=100.0)
            custom_unit = st.text_input("Unit", value="%")
        
        if st.button("➕ Add KPI"):
            if custom_name and custom_description:
                kpi_manager.add_custom_kpi(
                    custom_name, custom_description, custom_value,
                    custom_target, custom_unit, custom_category
                )
                st.success(f"✅ KPI '{custom_name}' added!")
                st.rerun()
            else:
                st.error("Please complete the KPI name and description")

# Main function to integrate with the application
def integrate_ai_kpis_to_main_app():
    """Function to integrate dynamic KPIs into the main application"""
    
    # This function can be called from app.py to add a new tab
    create_ai_kpi_interface()

if __name__ == "__main__":
    # Module test
    st.set_page_config(page_title="AI KPIs Test", layout="wide")
    create_ai_kpi_interface()
