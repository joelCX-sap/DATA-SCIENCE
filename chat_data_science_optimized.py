import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
import warnings
warnings.filterwarnings('ignore')

# Machine Learning imports (optional)
try:
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import silhouette_score
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

# Statistical analysis
try:
    from scipy import stats
    STATS_AVAILABLE = True
except ImportError:
    STATS_AVAILABLE = False

# Import LLM functionality
try:
    from dotenv import load_dotenv
    load_dotenv()
    
    from gen_ai_hub.proxy.core.proxy_clients import get_proxy_client
    from gen_ai_hub.proxy.langchain.openai import ChatOpenAI
    
    proxy_client = get_proxy_client('gen-ai-hub')
    MODEL_NAME = "gpt-4.1"
    
    def ask_optimized_llm(prompt: str, context: str = "") -> str:
        try:
            llm = ChatOpenAI(proxy_model_name=MODEL_NAME, proxy_client=proxy_client)
            full_prompt = f"{context}\n\n{prompt}" if context else prompt
            result = llm.invoke(full_prompt)
            return result.content
        except Exception as e:
            st.error(f"⚠️ Error in LLM call: {e}")
            return None
            
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False
    def ask_optimized_llm(prompt: str, context: str = "") -> str:
        return "Generative AI not available. Install SAP Generative AI Hub dependencies."

@dataclass
class OptimizedAnalysisResult:
    """Optimized result of complete analysis"""
    summary: Dict[str, Any]
    patterns: Dict[str, Any]
    clusters: Dict[str, Any]
    anomalies: Dict[str, Any]
    kpis: Dict[str, Any]
    recommendations: List[str]
    charts: Dict[str, Any]
    ai_analysis: str
    timestamp: str

class OptimizedDataScienceAnalyzer:
    """Optimized analyzer that combines chat, KPI and data science"""
    
    def __init__(self):
        self.df_maintenance = None
        self.df_equipments = None
        self.analysis_cache = {}
        
    def load_data(self, df_maintenance: pd.DataFrame, df_equipments: pd.DataFrame = None):
        """Load and prepare data in an optimized way"""
        self.df_maintenance = df_maintenance.copy()
        self.df_equipments = df_equipments.copy() if df_equipments is not None else None
        
        # Basic data preparation
        self._prepare_basic_features()
        
    def _prepare_basic_features(self):
        """Prepare basic features efficiently"""
        if self.df_maintenance is None:
            return
            
        df = self.df_maintenance
        
        # Convert dates only if necessary
        date_columns = ['fecha_entrada', 'fecha_cierre_tecnico']
        for col in date_columns:
            if col in df.columns and not pd.api.types.is_datetime64_any_dtype(df[col]):
                df[col] = pd.to_datetime(df[col], errors='coerce')
        
        # Basic temporal features
        if 'fecha_entrada' in df.columns:
            df['año'] = df['fecha_entrada'].dt.year
            df['mes'] = df['fecha_entrada'].dt.month
            df['trimestre'] = df['fecha_entrada'].dt.quarter
        
        # Status features
        if 'nombre_status_sistema' in df.columns:
            df['orden_cerrada'] = df['nombre_status_sistema'].str.contains('CERR|CLOS', case=False, na=False).astype(int)
        
        if 'no_ejecutada' in df.columns:
            df['orden_retrasada'] = (df['no_ejecutada'] == 'X').astype(int)
        
        # Resolution time
        if 'fecha_entrada' in df.columns and 'fecha_cierre_tecnico' in df.columns:
            df['tiempo_resolucion_dias'] = (df['fecha_cierre_tecnico'] - df['fecha_entrada']).dt.days
    
    def analyze_with_prompt(self, user_prompt: str) -> OptimizedAnalysisResult:
        """Complete optimized analysis based on user prompt"""
        
        # 1. QUICK PATTERN ANALYSIS
        patterns = self._quick_pattern_analysis()
        
        # 2. LIGHT CLUSTERING (only if ML is available)
        clusters = self._quick_clustering() if ML_AVAILABLE else {}
        
        # 3. BASIC ANOMALY DETECTION
        anomalies = self._quick_anomaly_detection()
        
        # 4. DYNAMIC KPIs
        kpis = self._calculate_dynamic_kpis()
        
        # 5. EXECUTIVE SUMMARY
        summary = self._create_executive_summary(patterns, clusters, anomalies, kpis)
        
        # 6. AUTOMATIC CHARTS
        charts = self._generate_auto_charts()
        
        # 7. RECOMMENDATIONS
        recommendations = self._generate_smart_recommendations(patterns, clusters, anomalies, kpis)
        
        # 8. AI ANALYSIS (if available)
        ai_analysis = ""
        if LLM_AVAILABLE:
            context = self._create_ai_context(summary, patterns, kpis)
            ai_analysis = ask_optimized_llm(user_prompt, context)
        
        return OptimizedAnalysisResult(
            summary=summary,
            patterns=patterns,
            clusters=clusters,
            anomalies=anomalies,
            kpis=kpis,
            recommendations=recommendations,
            charts=charts,
            ai_analysis=ai_analysis or "AI analysis not available",
            timestamp=datetime.now().isoformat()
        )
    
    def _quick_pattern_analysis(self) -> Dict[str, Any]:
        """Quick pattern analysis"""
        df = self.df_maintenance
        patterns = {}
        
        # Temporal patterns
        if 'mes' in df.columns:
            monthly_dist = df['mes'].value_counts().sort_index()
            patterns['monthly_pattern'] = monthly_dist.to_dict()
            patterns['peak_month'] = monthly_dist.idxmax()
            patterns['low_month'] = monthly_dist.idxmin()
        
        # Patterns by order class
        if 'clase_orden' in df.columns:
            class_dist = df['clase_orden'].value_counts().head(10)
            patterns['top_order_classes'] = class_dist.to_dict()
        
        # Patterns by planner
        if 'grupo_planificador' in df.columns:
            planner_dist = df['grupo_planificador'].value_counts().head(10)
            patterns['top_planners'] = planner_dist.to_dict()
        
        # Status patterns
        if 'nombre_status_sistema' in df.columns:
            status_dist = df['nombre_status_sistema'].value_counts().head(10)
            patterns['status_distribution'] = status_dist.to_dict()
        
        return patterns
    
    def _quick_clustering(self) -> Dict[str, Any]:
        """Quick and efficient clustering"""
        df = self.df_maintenance
        
        # Select available numeric features
        numeric_features = []
        potential_features = ['tiempo_resolucion_dias', 'año', 'mes', 'orden_cerrada', 'orden_retrasada']
        
        for feature in potential_features:
            if feature in df.columns:
                numeric_features.append(feature)
        
        if len(numeric_features) < 2:
            return {'error': 'Insufficient numeric features for clustering'}
        
        # Prepare data
        X = df[numeric_features].fillna(0)
        
        # Limit to sample for speed
        if len(X) > 5000:
            X = X.sample(n=5000, random_state=42)
        
        # Normalize
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Quick K-means
        n_clusters = min(4, len(X) // 100)  # Adaptive number of clusters
        if n_clusters < 2:
            n_clusters = 2
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=5)
        cluster_labels = kmeans.fit_predict(X_scaled)
        
        # Calculate silhouette score
        sil_score = silhouette_score(X_scaled, cluster_labels) if len(set(cluster_labels)) > 1 else 0
        
        # Create basic profiles
        cluster_profiles = {}
        for i in range(n_clusters):
            mask = cluster_labels == i
            cluster_data = X[mask]
            
            cluster_profiles[f'cluster_{i}'] = {
                'size': len(cluster_data),
                'percentage': len(cluster_data) / len(X) * 100,
                'avg_resolution_days': cluster_data['tiempo_resolucion_dias'].mean() if 'tiempo_resolucion_dias' in cluster_data.columns else 0
            }
        
        return {
            'n_clusters': n_clusters,
            'silhouette_score': sil_score,
            'features_used': numeric_features,
            'cluster_profiles': cluster_profiles
        }
    
    def _quick_anomaly_detection(self) -> Dict[str, Any]:
        """Quick anomaly detection"""
        df = self.df_maintenance
        anomalies = {}
        
        # Resolution time anomalies
        if 'tiempo_resolucion_dias' in df.columns:
            resolution_times = df['tiempo_resolucion_dias'].dropna()
            if len(resolution_times) > 10:
                q75, q25 = np.percentile(resolution_times, [75, 25])
                iqr = q75 - q25
                upper_bound = q75 + (1.5 * iqr)
                
                outliers = resolution_times[resolution_times > upper_bound]
                anomalies['resolution_time_outliers'] = {
                    'count': len(outliers),
                    'threshold_days': upper_bound,
                    'max_days': outliers.max() if len(outliers) > 0 else 0
                }
        
        # Equipment frequency anomalies
        if 'equipo' in df.columns:
            equipment_freq = df['equipo'].value_counts()
            high_freq_threshold = equipment_freq.quantile(0.95)
            high_freq_equipment = equipment_freq[equipment_freq > high_freq_threshold]
            
            anomalies['high_frequency_equipment'] = {
                'count': len(high_freq_equipment),
                'threshold': high_freq_threshold,
                'top_equipment': high_freq_equipment.head(5).to_dict()
            }
        
        return anomalies
    
    def _calculate_dynamic_kpis(self) -> Dict[str, Any]:
        """Calculate dynamic KPIs"""
        df = self.df_maintenance
        kpis = {}
        
        # Operational Efficiency KPI
        if 'orden_cerrada' in df.columns and 'tiempo_resolucion_dias' in df.columns:
            completion_rate = df['orden_cerrada'].mean()
            avg_resolution = df['tiempo_resolucion_dias'].mean()
            
            if avg_resolution > 0:
                operational_efficiency = (completion_rate * 100) / avg_resolution
                kpis['operational_efficiency'] = {
                    'value': operational_efficiency,
                    'unit': 'points/day',
                    'description': 'Operational efficiency',
                    'status': 'good' if operational_efficiency >= 5.0 else 'needs_improvement'
                }
        
        # Completion Rate KPI
        if 'orden_cerrada' in df.columns:
            completion_rate = df['orden_cerrada'].mean()
            kpis['completion_rate'] = {
                'value': completion_rate,
                'unit': 'ratio',
                'description': 'Order completion rate',
                'status': 'good' if completion_rate >= 0.8 else 'needs_improvement'
            }
        
        # Average Resolution Time KPI
        if 'tiempo_resolucion_dias' in df.columns:
            avg_resolution = df['tiempo_resolucion_dias'].mean()
            kpis['avg_resolution_time'] = {
                'value': avg_resolution,
                'unit': 'days',
                'description': 'Average resolution time',
                'status': 'good' if avg_resolution <= 30 else 'needs_improvement'
            }
        
        # Delay Rate KPI
        if 'orden_retrasada' in df.columns:
            delay_rate = df['orden_retrasada'].mean()
            kpis['delay_rate'] = {
                'value': delay_rate,
                'unit': 'ratio',
                'description': 'Delayed orders rate',
                'status': 'good' if delay_rate <= 0.1 else 'needs_improvement'
            }
        
        return kpis
    
    def _create_executive_summary(self, patterns, clusters, anomalies, kpis) -> Dict[str, Any]:
        """Create executive summary"""
        df = self.df_maintenance
        
        summary = {
            'total_orders': len(df),
            'analysis_period': {
                'start': df['fecha_entrada'].min().isoformat() if 'fecha_entrada' in df.columns else None,
                'end': df['fecha_entrada'].max().isoformat() if 'fecha_entrada' in df.columns else None
            },
            'key_metrics': {},
            'highlights': []
        }
        
        # Key metrics from KPIs
        for kpi_name, kpi_data in kpis.items():
            summary['key_metrics'][kpi_name] = kpi_data['value']
        
        # Automatic highlights
        if clusters.get('n_clusters', 0) > 1:
            summary['highlights'].append(f"Identified {clusters['n_clusters']} distinct maintenance patterns")
        
        if patterns.get('peak_month'):
            month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            peak_month_name = month_names[int(patterns['peak_month']) - 1]
            summary['highlights'].append(f"Peak activity in {peak_month_name}")
        
        if anomalies.get('resolution_time_outliers', {}).get('count', 0) > 0:
            count = anomalies['resolution_time_outliers']['count']
            summary['highlights'].append(f"Detected {count} orders with anomalous resolution time")
        
        return summary
    
    def _generate_auto_charts(self) -> Dict[str, Any]:
        """Generate chart configurations automatically"""
        charts = {}
        
        # Monthly orders chart
        charts['monthly_trend'] = {
            'type': 'line',
            'title': 'Monthly Orders Evolution',
            'data_source': 'monthly_pattern'
        }
        
        # Top order classes chart
        charts['top_order_classes'] = {
            'type': 'bar',
            'title': 'Top 10 Order Classes',
            'data_source': 'top_order_classes'
        }
        
        # Status distribution chart
        charts['status_distribution'] = {
            'type': 'pie',
            'title': 'Status Distribution',
            'data_source': 'status_distribution'
        }
        
        return charts
    
    def _generate_smart_recommendations(self, patterns, clusters, anomalies, kpis) -> List[str]:
        """Generate intelligent recommendations"""
        recommendations = []
        
        # KPI-based recommendations
        for kpi_name, kpi_data in kpis.items():
            if kpi_data['status'] == 'needs_improvement':
                if kpi_name == 'completion_rate':
                    recommendations.append("📋 Improve completion rate - Implement stricter order tracking")
                elif kpi_name == 'delay_rate':
                    recommendations.append("⏰ Reduce delay rate - Review planning processes")
                elif kpi_name == 'avg_resolution_time':
                    recommendations.append("🚀 Optimize resolution time - Analyze process bottlenecks")
        
        # Anomaly-based recommendations
        if anomalies.get('resolution_time_outliers', {}).get('count', 0) > 0:
            recommendations.append("🔍 Investigate orders with anomalous resolution times to identify causes")
        
        if anomalies.get('high_frequency_equipment', {}).get('count', 0) > 0:
            recommendations.append("🔧 Review high-frequency maintenance equipment - Consider preventive maintenance")
        
        # Pattern-based recommendations
        if patterns.get('peak_month'):
            recommendations.append("📊 Plan additional resources for peak activity month")
        
        # General recommendations
        recommendations.extend([
            "📈 Implement real-time monitoring dashboard",
            "🤖 Consider predictive maintenance based on historical data",
            "👥 Train teams in maintenance data analysis",
            "🔄 Establish continuous improvement cycles based on metrics"
        ])
        
        return recommendations[:8]  # Limit to 8 main recommendations
    
    def _create_ai_context(self, summary, patterns, kpis) -> str:
        """Create optimized context for AI"""
        context = f"""
TERNIUM MAINTENANCE ANALYSIS - OPTIMIZED CONTEXT

EXECUTIVE SUMMARY:
- Total orders: {summary['total_orders']:,}
- Period: {summary.get('analysis_period', {}).get('start', 'N/A')} to {summary.get('analysis_period', {}).get('end', 'N/A')}

MAIN KPIS:
{json.dumps(kpis, indent=2, default=str)}

IDENTIFIED PATTERNS:
- Peak month: {patterns.get('peak_month', 'N/A')}
- Top order classes: {list(patterns.get('top_order_classes', {}).keys())[:5]}
- Top planners: {list(patterns.get('top_planners', {}).keys())[:5]}

HIGHLIGHTS:
{chr(10).join(f"- {h}" for h in summary.get('highlights', []))}

Provide actionable insights based on this data.
        """
        return context
    
    def create_chart_from_data(self, chart_config: Dict, patterns: Dict) -> go.Figure:
        """Create chart based on configuration and pattern data"""
        chart_type = chart_config.get('type', 'bar')
        title = chart_config.get('title', 'Chart')
        data_source = chart_config.get('data_source', '')
        
        # Get pattern data
        data = patterns.get(data_source, {})
        
        if not data:
            fig = go.Figure()
            fig.add_annotation(text="No data available", x=0.5, y=0.5)
            return fig
        
        # Create chart by type
        if chart_type == 'bar':
            fig = px.bar(
                x=list(data.keys()),
                y=list(data.values()),
                title=title,
                labels={'x': 'Category', 'y': 'Count'}
            )
        elif chart_type == 'pie':
            fig = px.pie(
                values=list(data.values()),
                names=list(data.keys()),
                title=title
            )
        elif chart_type == 'line':
            fig = px.line(
                x=list(data.keys()),
                y=list(data.values()),
                title=title,
                markers=True
            )
        else:
            fig = px.bar(x=list(data.keys()), y=list(data.values()), title=title)
        
        fig.update_layout(height=400, showlegend=True)
        return fig

def create_optimized_data_science_interface():
    """Optimized interface that combines chat, KPI and data science"""
    
    st.title("🚀 Advanced AI Chat - Intelligent Maintenance Analysis")
    st.markdown("Combines data science, machine learning and generative AI for deep maintenance analysis.")
    
    # Check component availability
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    with col1:
        st.metric("Machine Learning", "✅" if ML_AVAILABLE else "⚠️")
    with col2:
        st.metric("LLM GenAI", "✅" if LLM_AVAILABLE else "❌")
    with col3:
        st.metric("Data Loaded", "✅" if 'df_maintenance' in st.session_state and st.session_state.df_maintenance is not None else "❌")
    with col4:
        st.metric("Available Records", f"{len(st.session_state.df_maintenance):,}" if 'df_maintenance' in st.session_state and st.session_state.df_maintenance is not None else "0")
    with col5:
        st.metric("Equipment", f"{len(st.session_state.df_equipments):,}" if 'df_equipments' in st.session_state and st.session_state.df_equipments is not None else "0")
    with col6:
        st.metric("Clustering", "✅" if ML_AVAILABLE else "❌")
        st.metric("Generative AI", "✅" if LLM_AVAILABLE else "❌")
    
    # Check available data
    if 'df_maintenance' not in st.session_state or st.session_state.df_maintenance is None:
        st.warning("⚠️ No maintenance data loaded. Please load the data first in the main page.")
        return
    
    # Initialize optimized analyzer
    if 'optimized_analyzer' not in st.session_state:
        st.session_state.optimized_analyzer = OptimizedDataScienceAnalyzer()
        with st.spinner("🔄 Preparing optimized analyzer..."):
            st.session_state.optimized_analyzer.load_data(
                st.session_state.df_maintenance,
                st.session_state.df_equipments
            )
    
    analyzer = st.session_state.optimized_analyzer
    
    # Show data information
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Records", f"{len(st.session_state.df_maintenance):,}")
    with col2:
        st.metric("Equipment", f"{len(st.session_state.df_equipments):,}" if st.session_state.df_equipments is not None else "N/A")
    with col3:
        period_days = (analyzer.df_maintenance['fecha_entrada'].max() - analyzer.df_maintenance['fecha_entrada'].min()).days if 'fecha_entrada' in analyzer.df_maintenance.columns else 0
        st.metric("Period (days)", period_days)
    
    # Create tabs for different analysis sections
    tab1, tab2, tab3, tab4 = st.tabs(["🧠 AI Analysis", "📊 Clustering", "🔍 Components", "⚠️ Anomalies"])
    
    with tab1:
        st.markdown("### 🧠 Intelligent AI Analysis")
        st.markdown("Combine data science, machine learning and generative AI for deep maintenance analysis.")
        
        # Initialize chat messages for AI Analysis tab
        if 'ai_analysis_chat_messages' not in st.session_state:
            st.session_state.ai_analysis_chat_messages = [
                {
                    "role": "assistant",
                    "content": """Hello! I'm your **AI Analysis Assistant** 🧠

**What can I do for you?**
With a single query, I automatically execute:

🔍 **Pattern Analysis** - Temporal trends and distributions
📊 **Intelligent Clustering** - Automatic order segmentation  
⚠️ **Anomaly Detection** - Identification of atypical cases
📈 **Dynamic KPIs** - Key metrics calculated in real time
📊 **Automatic Charts** - Intelligently generated visualizations
🤖 **AI Analysis** - Insights and recommendations with generative AI
💡 **Recommendations** - Specific actions based on data

**Query examples:**
• "Analyze maintenance performance"
• "What patterns are there in PM orders?"
• "Identify problems and opportunities"
• "Generate a complete executive report"

**Write your query and get a complete analysis in seconds!** ⚡"""
                }
            ]
        
        # Show chat messages for AI Analysis
        for message in st.session_state.ai_analysis_chat_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # Chat input for AI Analysis
        if prompt := st.chat_input("Write your query for AI analysis...", key="ai_analysis_input"):
            st.session_state.ai_analysis_chat_messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate AI analysis
            with st.chat_message("assistant"):
                with st.spinner("🧠 Executing AI analysis..."):
                    result = analyzer.analyze_with_prompt(prompt)
                    
                    response = f"# 🧠 AI Analysis Results\n\n"
                    response += f"**Query:** {prompt}\n\n"
                    
                    # AI Analysis
                    if result.ai_analysis and result.ai_analysis != "AI analysis not available":
                        response += "## 🤖 GENERATIVE AI ANALYSIS\n"
                        response += result.ai_analysis
                        response += "\n\n"
                    else:
                        response += "## ⚠️ AI Analysis Not Available\n"
                        response += "Generative AI functionality is not currently available. Please check your configuration.\n\n"
                    
                    # Executive Summary
                    response += "## 📋 EXECUTIVE SUMMARY\n"
                    response += f"Total Orders: {result.summary['total_orders']:,}\n"
                    
                    if result.summary['highlights']:
                        response += "Key Highlights:\n"
                        for highlight in result.summary['highlights']:
                            response += f"• {highlight}\n"
                    
                    st.markdown(response)
                    st.session_state.ai_analysis_chat_messages.append({"role": "assistant", "content": response})
    
    with tab2:
        st.markdown("### 📊 Clustering Analysis")
        st.markdown("Automatic segmentation and pattern identification in maintenance data.")
        
        if st.button("🔄 Run Clustering Analysis", key="clustering_btn"):
            with st.spinner("📊 Performing clustering analysis..."):
                result = analyzer.analyze_with_prompt("Perform clustering analysis")
                
                if result.clusters and not result.clusters.get('error'):
                    st.success("✅ Clustering analysis completed!")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Clusters Identified", result.clusters.get('n_clusters', 0))
                    with col2:
                        st.metric("Quality Score", f"{result.clusters.get('silhouette_score', 0):.3f}")
                    with col3:
                        st.metric("Features Used", len(result.clusters.get('features_used', [])))
                    
                    if result.clusters.get('cluster_profiles'):
                        st.subheader("📊 Cluster Profiles")
                        for cluster_id, profile in result.clusters['cluster_profiles'].items():
                            with st.expander(f"🔍 {cluster_id.replace('_', ' ').title()} - {profile['size']} orders ({profile['percentage']:.1f}%)"):
                                st.write(f"**Size:** {profile['size']} orders")
                                st.write(f"**Percentage:** {profile['percentage']:.1f}%")
                                if 'avg_resolution_days' in profile:
                                    st.write(f"**Avg Resolution Time:** {profile['avg_resolution_days']:.1f} days")
                else:
                    st.error("❌ Clustering analysis failed or insufficient data available.")
                    if result.clusters.get('error'):
                        st.error(f"Error: {result.clusters['error']}")
    
    with tab3:
        st.markdown("### 🔍 Component Analysis")
        st.markdown("Detailed analysis of maintenance components and patterns.")
        
        if st.button("🔍 Analyze Components", key="components_btn"):
            with st.spinner("🔍 Analyzing components..."):
                result = analyzer.analyze_with_prompt("Analyze maintenance components and patterns")
                
                st.success("✅ Component analysis completed!")
                
                # Detected Patterns
                if result.patterns:
                    st.subheader("🔍 Detected Patterns")
                    
                    if result.patterns.get('peak_month'):
                        month_names = ['January', 'February', 'March', 'April', 'May', 'June', 
                                     'July', 'August', 'September', 'October', 'November', 'December']
                        peak_month_name = month_names[int(result.patterns['peak_month']) - 1]
                        st.info(f"📅 **Peak Activity Month:** {peak_month_name}")
                    
                    if result.patterns.get('top_order_classes'):
                        st.subheader("🔧 Top Order Classes")
                        for i, (class_name, count) in enumerate(list(result.patterns['top_order_classes'].items())[:5], 1):
                            st.write(f"{i}. **{class_name}**: {count} orders")
                    
                    if result.patterns.get('top_planners'):
                        st.subheader("👥 Top Planners")
                        for i, (planner, count) in enumerate(list(result.patterns['top_planners'].items())[:5], 1):
                            st.write(f"{i}. **{planner}**: {count} orders")
                
                # Generated Charts
                if result.charts:
                    st.subheader("📊 Component Charts")
                    for chart_name, chart_config in result.charts.items():
                        try:
                            fig = analyzer.create_chart_from_data(chart_config, result.patterns)
                            st.plotly_chart(fig, use_container_width=True)
                        except Exception as e:
                            st.error(f"Error creating chart {chart_name}: {e}")
    
    with tab4:
        st.markdown("### ⚠️ Anomaly Detection")
        st.markdown("Identification and analysis of anomalous patterns in maintenance data.")
        
        if st.button("⚠️ Detect Anomalies", key="anomalies_btn"):
            with st.spinner("⚠️ Detecting anomalies..."):
                result = analyzer.analyze_with_prompt("Detect anomalies in maintenance data")
                
                st.success("✅ Anomaly detection completed!")
                
                # Detected Anomalies
                if result.anomalies:
                    st.subheader("⚠️ Detected Anomalies")
                    
                    if result.anomalies.get('resolution_time_outliers'):
                        count = result.anomalies['resolution_time_outliers']['count']
                        threshold = result.anomalies['resolution_time_outliers']['threshold_days']
                        max_days = result.anomalies['resolution_time_outliers']['max_days']
                        
                        st.warning(f"⏱️ **Resolution Time Anomalies**")
                        st.write(f"• **Count:** {count} orders")
                        st.write(f"• **Threshold:** {threshold:.1f} days")
                        st.write(f"• **Maximum:** {max_days:.1f} days")
                    
                    if result.anomalies.get('high_frequency_equipment'):
                        count = result.anomalies['high_frequency_equipment']['count']
                        threshold = result.anomalies['high_frequency_equipment']['threshold']
                        
                        st.warning(f"🔧 **High Frequency Equipment**")
                        st.write(f"• **Count:** {count} equipment")
                        st.write(f"• **Threshold:** {threshold:.1f} orders")
                        
                        if result.anomalies['high_frequency_equipment'].get('top_equipment'):
                            st.write("**Top Equipment:**")
                            for equipment, freq in result.anomalies['high_frequency_equipment']['top_equipment'].items():
                                st.write(f"  - {equipment}: {freq} orders")
                else:
                    st.info("✅ No significant anomalies detected in the current dataset.")
                
                # Recommendations based on anomalies
                if result.recommendations:
                    st.subheader("💡 Recommendations")
                    anomaly_recommendations = [rec for rec in result.recommendations if any(word in rec.lower() for word in ['anomal', 'outlier', 'investigate', 'review'])]
                    if anomaly_recommendations:
                        for i, rec in enumerate(anomaly_recommendations, 1):
                            st.write(f"{i}. {rec}")
                    else:
                        st.write("• Regular monitoring and analysis recommended")
                        st.write("• Continue with preventive maintenance schedules")
    
    st.markdown("---")
    
    # Initialize chat messages
    if 'optimized_chat_messages' not in st.session_state:
        st.session_state.optimized_chat_messages = [
            {
                "role": "assistant",
                "content": """Hello! I'm your **Optimized Intelligent Analysis Assistant** 🚀

**What can I do for you?**
With a single query, I automatically execute:

🔍 **Pattern Analysis** - Temporal trends and distributions
📊 **Intelligent Clustering** - Automatic order segmentation  
⚠️ **Anomaly Detection** - Identification of atypical cases
📈 **Dynamic KPIs** - Key metrics calculated in real time
📊 **Automatic Charts** - Intelligently generated visualizations
🤖 **AI Analysis** - Insights and recommendations with generative AI
💡 **Recommendations** - Specific actions based on data

**Query examples:**
• "Analyze maintenance performance"
• "What patterns are there in PM orders?"
• "Identify problems and opportunities"
• "Generate a complete executive report"

**Write your query and get a complete analysis in seconds!** ⚡"""
            }
        ]
    
    # Show chat messages
    for message in st.session_state.optimized_chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Write your query for complete analysis..."):
        st.session_state.optimized_chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate complete analysis
        with st.chat_message("assistant"):
            with st.spinner("🚀 Executing optimized complete analysis..."):
                
                # Execute analysis
                result = analyzer.analyze_with_prompt(prompt)
                
                # Show results
                response = f"# 🧠 Complete Analysis Executed\n\n"
                response += f"**Query:** {prompt}\n\n"
                
                # Executive Summary
                response += "## 📋 EXECUTIVE SUMMARY\n"
                response += f"Total Orders: {result.summary['total_orders']:,}\n"
                response += "Key Metrics:\n"
                
                if result.summary['key_metrics']:
                    for metric, value in result.summary['key_metrics'].items():
                        if isinstance(value, float):
                            if 'rate' in metric or 'ratio' in metric:
                                response += f"Operational Efficiency: {value:.1%}\n"
                            elif 'time' in metric:
                                response += f"Completion Rate: {value:.1%}\n"
                            else:
                                response += f"Avg Resolution Time: {value:.1f} days\n"
                        else:
                            response += f"Delay Rate: {value:.1%}\n"
                
                if result.summary['highlights']:
                    response += "Highlights:\n"
                    for highlight in result.summary['highlights']:
                        response += f"{highlight}\n"
                
                response += "\n"
                
                # Dynamic KPIs
                if result.kpis:
                    response += "## 📈 DYNAMIC KPIs\n"
                    
                    # Show KPIs in metrics
                    kpi_cols = st.columns(min(len(result.kpis), 4))
                    for i, (kpi_name, kpi_data) in enumerate(result.kpis.items()):
                        with kpi_cols[i % len(kpi_cols)]:
                            value = kpi_data['value']
                            if isinstance(value, float):
                                if 'ratio' in kpi_data.get('unit', ''):
                                    display_value = f"{value:.1%}"
                                elif 'days' in kpi_data.get('unit', ''):
                                    display_value = f"{value:.1f}"
                                else:
                                    display_value = f"{value:.2f}"
                            else:
                                display_value = str(value)
                            
                            status_emoji = "🟢" if kpi_data.get('status') == 'good' else "🟡"
                            st.metric(
                                f"{status_emoji} {kpi_name.replace('_', ' ').title()}",
                                display_value,
                                help=kpi_data.get('description', '')
                            )
                    
                    response += "\n"
                    for kpi_name, kpi_data in result.kpis.items():
                        status_emoji = "🟢" if kpi_data.get('status') == 'good' else "🟡"
                        response += f"{status_emoji} **{kpi_name.replace('_', ' ').title()}**: {kpi_data['description']}\n"
                    
                    response += "\n"
                
                # Detected Patterns
                if result.patterns:
                    response += "## 🔍 DETECTED PATTERNS\n"
                    
                    if result.patterns.get('peak_month'):
                        month_names = ['January', 'February', 'March', 'April', 'May', 'June', 
                                     'July', 'August', 'September', 'October', 'November', 'December']
                        peak_month_name = month_names[int(result.patterns['peak_month']) - 1]
                        response += f"📅 **Peak Month:** {peak_month_name}\n"
                    
                    if result.patterns.get('top_order_classes'):
                        response += f"🔧 **Top Order Classes:** {', '.join(list(result.patterns['top_order_classes'].keys())[:5])}\n"
                    
                    if result.patterns.get('top_planners'):
                        response += f"👥 **Top Planners:** {', '.join(list(result.patterns['top_planners'].keys())[:3])}\n"
                    
                    response += "\n"
                
                # Clustering Analysis
                if result.clusters and not result.clusters.get('error'):
                    response += "## 📊 CLUSTERING ANALYSIS\n"
                    response += f"✅ **Clusters identified:** {result.clusters.get('n_clusters', 0)}\n"
                    response += f"✅ **Quality (Silhouette Score):** {result.clusters.get('silhouette_score', 0):.3f}\n"
                    
                    if result.clusters.get('cluster_profiles'):
                        response += "\n**Cluster Profiles:**\n"
                        for cluster_id, profile in result.clusters['cluster_profiles'].items():
                            response += f"• **{cluster_id}**: {profile['size']} orders ({profile['percentage']:.1f}%)\n"
                    
                    response += "\n"
                
                # Detected Anomalies
                if result.anomalies:
                    response += "## ⚠️ DETECTED ANOMALIES\n"
                    
                    if result.anomalies.get('resolution_time_outliers'):
                        count = result.anomalies['resolution_time_outliers']['count']
                        threshold = result.anomalies['resolution_time_outliers']['threshold_days']
                        response += f"⏱️ **Resolution Time:** {count} orders with more than {threshold:.1f} days\n"
                    
                    if result.anomalies.get('high_frequency_equipment'):
                        count = result.anomalies['high_frequency_equipment']['count']
                        response += f"🔧 **High Frequency Equipment:** {count} equipment require special attention\n"
                    
                    response += "\n"
                
                # Generated Charts
                if result.charts:
                    response += "## 📊 GENERATED CHARTS\n"
                    
                    # Create charts
                    for chart_name, chart_config in result.charts.items():
                        try:
                            fig = analyzer.create_chart_from_data(chart_config, result.patterns)
                            st.plotly_chart(fig, use_container_width=True)
                        except Exception as e:
                            st.error(f"Error creating chart {chart_name}: {e}")
                    
                    response += "Charts shown above ⬆️\n\n"
                
                # Recommendations
                if result.recommendations:
                    response += "## 💡 RECOMMENDATIONS\n"
                    for i, rec in enumerate(result.recommendations, 1):
                        response += f"{i}. {rec}\n"
                    
                    response += "\n"
                
                # AI Analysis
                if result.ai_analysis and result.ai_analysis != "AI analysis not available":
                    response += "## 🤖 GENERATIVE AI ANALYSIS\n"
                    response += result.ai_analysis
                    response += "\n\n"
                
                response += "✅ **COMPLETE ANALYSIS FINISHED**\n"
                response += "All analyses were executed automatically. Do you need to dive deeper into any specific aspect?"
                
                st.markdown(response)
                st.session_state.optimized_chat_messages.append({"role": "assistant", "content": response})

# Main function to integrate with the application
def integrate_optimized_data_science_to_main_app():
    """Function to integrate the optimized module into the main application"""
    create_optimized_data_science_interface()

if __name__ == "__main__":
    # Module test
    st.set_page_config(page_title="Optimized Analysis Test", layout="wide")
    create_optimized_data_science_interface()
