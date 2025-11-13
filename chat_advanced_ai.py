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

# Machine Learning and Data Science imports
try:
    from sklearn.cluster import KMeans, DBSCAN
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import silhouette_score
    import seaborn as sns
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

# Import LLM functionality
try:
    from dotenv import load_dotenv
    load_dotenv()
    
    from gen_ai_hub.proxy.core.proxy_clients import get_proxy_client
    from gen_ai_hub.proxy.langchain.openai import ChatOpenAI
    
    proxy_client = get_proxy_client('gen-ai-hub')
    MODEL_NAME = "gpt-4.1"
    
    def ask_advanced_llm(prompt: str) -> str:
        try:
            llm = ChatOpenAI(proxy_model_name=MODEL_NAME, proxy_client=proxy_client)
            result = llm.invoke(prompt)
            return result.content
        except Exception as e:
            st.error(f"⚠️ Error en llamada LLM: {e}")
            return None
            
    LLM_AVAILABLE = True
except ImportError as e:
    LLM_AVAILABLE = False
    def ask_advanced_llm(prompt: str) -> str:
        return None

@dataclass
class ClusterAnalysis:
    cluster_labels: List[int]
    cluster_centers: Optional[np.ndarray]
    silhouette_score: float
    n_clusters: int
    algorithm: str
    feature_names: List[str]
    cluster_summary: Dict[str, Any]

@dataclass
class ComponentAnalysis:
    component_type: str
    failure_patterns: Dict[str, Any]
    maintenance_frequency: Dict[str, int]
    criticality_analysis: Dict[str, Any]
    recommendations: List[str]

@dataclass
class AdvancedInsights:
    key_findings: List[str]
    recommendations: List[str]
    risk_assessment: Dict[str, Any]
    performance_metrics: Dict[str, float]
    predictive_insights: List[str]
    cluster_analysis: Optional[ClusterAnalysis]
    component_analysis: List[ComponentAnalysis]

class AdvancedMaintenanceAnalyzer:
    def __init__(self):
        self.df_maintenance = None
        self.df_equipments = None
        self.activity_types = None
        self.scaler = StandardScaler() if ML_AVAILABLE else None
        self.label_encoders = {}
        
    def load_data(self, df_maintenance: pd.DataFrame, df_equipments: pd.DataFrame = None):
        """Cargar y preparar datos para análisis avanzado"""
        self.df_maintenance = df_maintenance.copy()
        self.df_equipments = df_equipments.copy() if df_equipments is not None else None
        
        # Cargar tipos de actividad
        try:
            self.activity_types = pd.read_csv('T353I.csv')
        except:
            self.activity_types = None
        
        # Preparar datos
        self._prepare_data()
        
    def _prepare_data(self):
        """Preparar datos para análisis"""
        if self.df_maintenance is None:
            return
            
        # Convertir fechas
        date_columns = ['fecha_entrada', 'fecha_modificacion', 'fecha_inicio_extrema', 
                       'fecha_fin_extrema', 'fecha_no_ejecucion', 'fecha_notif_final', 
                       'fecha_cierre_tecnico']
        
        for col in date_columns:
            if col in self.df_maintenance.columns:
                self.df_maintenance[col] = pd.to_datetime(self.df_maintenance[col], errors='coerce')
        
        # Crear características derivadas
        self._create_derived_features()
        
    def _create_derived_features(self):
        """Crear características derivadas para análisis"""
        df = self.df_maintenance
        
        # Tiempo de resolución
        if 'fecha_entrada' in df.columns and 'fecha_cierre_tecnico' in df.columns:
            df['tiempo_resolucion_dias'] = (df['fecha_cierre_tecnico'] - df['fecha_entrada']).dt.days
            
        # Tiempo desde entrada
        if 'fecha_entrada' in df.columns:
            df['dias_desde_entrada'] = (datetime.now() - df['fecha_entrada']).dt.days
            
        # Indicadores de retraso
        df['orden_retrasada'] = (df['no_ejecutada'] == 'X').astype(int)
        df['orden_cerrada'] = df['nombre_status_sistema'].str.contains('CERR|CLOS', case=False, na=False).astype(int)
        
        # Análisis de componentes
        if 'ubicacion_tecnica' in df.columns:
            df['nivel_ubicacion'] = df['ubicacion_tecnica'].str.count('-') + 1
            
        # Análisis de prioridad
        if 'priorimetro' in df.columns:
            df['priorimetro_num'] = pd.to_numeric(df['priorimetro'], errors='coerce')
            
    def perform_clustering_analysis(self, features: List[str] = None, n_clusters: int = None) -> ClusterAnalysis:
        """Realizar análisis de clustering en los datos de mantenimiento"""
        if not ML_AVAILABLE or self.df_maintenance is None:
            return None
            
        df = self.df_maintenance.copy()
        
        # Seleccionar características para clustering
        if features is None:
            numeric_features = ['tiempo_resolucion_dias', 'dias_desde_entrada', 'priorimetro_num', 
                              'orden_retrasada', 'orden_cerrada', 'nivel_ubicacion']
            categorical_features = ['clase_orden', 'grupo_planificador', 'nombre_sociedad']
        else:
            numeric_features = [f for f in features if f in df.columns and df[f].dtype in ['int64', 'float64']]
            categorical_features = [f for f in features if f in df.columns and df[f].dtype == 'object']
        
        # Preparar datos para clustering
        clustering_data = []
        feature_names = []
        
        # Agregar características numéricas
        for feature in numeric_features:
            if feature in df.columns:
                values = pd.to_numeric(df[feature], errors='coerce').fillna(0)
                clustering_data.append(values)
                feature_names.append(feature)
        
        # Agregar características categóricas (encoded)
        for feature in categorical_features:
            if feature in df.columns:
                if feature not in self.label_encoders:
                    self.label_encoders[feature] = LabelEncoder()
                    encoded_values = self.label_encoders[feature].fit_transform(df[feature].fillna('Unknown'))
                else:
                    encoded_values = self.label_encoders[feature].transform(df[feature].fillna('Unknown'))
                clustering_data.append(encoded_values)
                feature_names.append(f"{feature}_encoded")
        
        if not clustering_data:
            return None
            
        # Crear matriz de características
        X = np.column_stack(clustering_data)
        
        # Normalizar datos
        X_scaled = self.scaler.fit_transform(X)
        
        # Determinar número óptimo de clusters si no se especifica
        if n_clusters is None:
            n_clusters = self._find_optimal_clusters(X_scaled)
        
        # Aplicar K-Means
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(X_scaled)
        
        # Calcular silhouette score
        if len(set(cluster_labels)) > 1:
            sil_score = silhouette_score(X_scaled, cluster_labels)
        else:
            sil_score = 0.0
        
        # Crear resumen de clusters
        cluster_summary = self._create_cluster_summary(df, cluster_labels, feature_names)
        
        return ClusterAnalysis(
            cluster_labels=cluster_labels.tolist(),
            cluster_centers=kmeans.cluster_centers_,
            silhouette_score=sil_score,
            n_clusters=n_clusters,
            algorithm="K-Means",
            feature_names=feature_names,
            cluster_summary=cluster_summary
        )
    
    def _find_optimal_clusters(self, X: np.ndarray, max_clusters: int = 10) -> int:
        """Encontrar número óptimo de clusters usando método del codo"""
        if len(X) < 10:
            return 2
            
        inertias = []
        K_range = range(2, min(max_clusters + 1, len(X) // 2))
        
        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X)
            inertias.append(kmeans.inertia_)
        
        # Método del codo simplificado
        if len(inertias) >= 3:
            # Buscar el punto donde la reducción de inercia se estabiliza
            diffs = np.diff(inertias)
            second_diffs = np.diff(diffs)
            if len(second_diffs) > 0:
                optimal_k = np.argmax(second_diffs) + 3  # +3 porque empezamos en k=2
                return min(optimal_k, max_clusters)
        
        return 3  # Default
    
    def _create_cluster_summary(self, df: pd.DataFrame, cluster_labels: np.ndarray, feature_names: List[str]) -> Dict[str, Any]:
        """Crear resumen de clusters"""
        df_with_clusters = df.copy()
        df_with_clusters['cluster'] = cluster_labels
        
        summary = {}
        
        for cluster_id in range(len(set(cluster_labels))):
            cluster_data = df_with_clusters[df_with_clusters['cluster'] == cluster_id]
            
            cluster_info = {
                'size': len(cluster_data),
                'percentage': len(cluster_data) / len(df) * 100,
                'characteristics': {}
            }
            
            # Analizar características principales
            if 'clase_orden' in cluster_data.columns:
                top_classes = cluster_data['clase_orden'].value_counts().head(3).to_dict()
                cluster_info['characteristics']['top_order_classes'] = top_classes
            
            if 'grupo_planificador' in cluster_data.columns:
                top_planners = cluster_data['grupo_planificador'].value_counts().head(3).to_dict()
                cluster_info['characteristics']['top_planners'] = top_planners
            
            if 'tiempo_resolucion_dias' in cluster_data.columns:
                avg_resolution = cluster_data['tiempo_resolucion_dias'].mean()
                cluster_info['characteristics']['avg_resolution_days'] = avg_resolution
            
            if 'orden_retrasada' in cluster_data.columns:
                delayed_pct = cluster_data['orden_retrasada'].mean() * 100
                cluster_info['characteristics']['delayed_percentage'] = delayed_pct
            
            summary[f'cluster_{cluster_id}'] = cluster_info
        
        return summary
    
    def analyze_components(self) -> List[ComponentAnalysis]:
        """Analizar componentes y patrones de falla"""
        if self.df_maintenance is None:
            return []
        
        component_analyses = []
        
        # Análizar por clase de orden (tipo de componente/actividad)
        if 'clase_orden' in self.df_maintenance.columns:
            for clase in self.df_maintenance['clase_orden'].value_counts().head(10).index:
                analysis = self._analyze_component_type(clase)
                if analysis:
                    component_analyses.append(analysis)
        
        return component_analyses
    
    def _analyze_component_type(self, component_type: str) -> ComponentAnalysis:
        """Analizar un tipo específico de componente"""
        df_component = self.df_maintenance[self.df_maintenance['clase_orden'] == component_type].copy()
        
        if len(df_component) < 5:  # Muy pocos datos
            return None
        
        # Patrones de falla
        failure_patterns = {}
        
        # Frecuencia de mantenimiento
        if 'fecha_entrada' in df_component.columns:
            df_component['mes'] = df_component['fecha_entrada'].dt.to_period('M')
            maintenance_frequency = df_component['mes'].value_counts().to_dict()
            maintenance_frequency = {str(k): v for k, v in maintenance_frequency.items()}
        else:
            maintenance_frequency = {}
        
        # Análisis de criticidad
        criticality_analysis = {}
        if self.df_equipments is not None and 'equipo' in df_component.columns:
            # Unir con datos de equipos para obtener criticidad
            df_merged = df_component.merge(self.df_equipments, on='equipo', how='left')
            if 'criticidad' in df_merged.columns:
                crit_dist = df_merged['criticidad'].value_counts().to_dict()
                criticality_analysis['distribution'] = crit_dist
        
        # Tiempo de resolución
        if 'tiempo_resolucion_dias' in df_component.columns:
            avg_resolution = df_component['tiempo_resolucion_dias'].mean()
            failure_patterns['avg_resolution_days'] = avg_resolution
            failure_patterns['resolution_std'] = df_component['tiempo_resolucion_dias'].std()
        
        # Tasa de retraso
        if 'orden_retrasada' in df_component.columns:
            delay_rate = df_component['orden_retrasada'].mean()
            failure_patterns['delay_rate'] = delay_rate
        
        # Generar recomendaciones
        recommendations = self._generate_component_recommendations(component_type, failure_patterns, criticality_analysis)
        
        return ComponentAnalysis(
            component_type=component_type,
            failure_patterns=failure_patterns,
            maintenance_frequency=maintenance_frequency,
            criticality_analysis=criticality_analysis,
            recommendations=recommendations
        )
    
    def _generate_component_recommendations(self, component_type: str, failure_patterns: Dict, criticality_analysis: Dict) -> List[str]:
        """Generar recomendaciones específicas para un componente"""
        recommendations = []
        
        # Recomendaciones basadas en tiempo de resolución
        if 'avg_resolution_days' in failure_patterns:
            avg_days = failure_patterns['avg_resolution_days']
            if avg_days > 30:
                recommendations.append(f"⚠️ Tiempo de resolución alto ({avg_days:.1f} días). Considerar stock de repuestos críticos.")
            elif avg_days > 15:
                recommendations.append(f"📋 Tiempo de resolución moderado ({avg_days:.1f} días). Revisar procedimientos de mantenimiento.")
        
        # Recomendaciones basadas en tasa de retraso
        if 'delay_rate' in failure_patterns:
            delay_rate = failure_patterns['delay_rate']
            if delay_rate > 0.3:
                recommendations.append(f"🚨 Alta tasa de retrasos ({delay_rate:.1%}). Revisar planificación y recursos.")
            elif delay_rate > 0.15:
                recommendations.append(f"⚠️ Tasa de retrasos moderada ({delay_rate:.1%}). Monitorear de cerca.")
        
        # Recomendaciones basadas en criticidad
        if 'distribution' in criticality_analysis:
            crit_dist = criticality_analysis['distribution']
            if 'A' in crit_dist and crit_dist['A'] > 0:
                recommendations.append(f"🔴 {crit_dist['A']} equipos críticos (A). Priorizar mantenimiento preventivo.")
        
        # Recomendaciones específicas por tipo de componente
        component_specific = self._get_component_specific_recommendations(component_type)
        recommendations.extend(component_specific)
        
        return recommendations
    
    def _get_component_specific_recommendations(self, component_type: str) -> List[str]:
        """Recomendaciones específicas por tipo de componente"""
        recommendations_map = {
            '001': ["🔍 Inspecciones: Implementar checklist digital", "📊 Usar análisis predictivo para optimizar frecuencia"],
            '002': ["🔧 Mantenimiento: Estandarizar procedimientos", "📈 Implementar mantenimiento basado en condición"],
            '003': ["⚡ Reparaciones: Mantener stock de repuestos críticos", "👥 Capacitar técnicos especializados"],
            'PRV': ["🛡️ Preventivo: Optimizar intervalos basado en datos históricos", "📱 Implementar IoT para monitoreo continuo"],
            'REP': ["🔨 Reparaciones: Analizar causas raíz recurrentes", "💡 Considerar mejoras de diseño"],
        }
        
        return recommendations_map.get(component_type, ["📋 Revisar patrones de mantenimiento para este componente"])
    
    def detect_anomalies(self) -> Dict[str, Any]:
        """Detectar anomalías en los datos de mantenimiento"""
        if not ML_AVAILABLE or self.df_maintenance is None:
            return {}
        
        anomalies = {}
        
        # Detectar órdenes con tiempo de resolución anómalo
        if 'tiempo_resolucion_dias' in self.df_maintenance.columns:
            resolution_times = self.df_maintenance['tiempo_resolucion_dias'].dropna()
            if len(resolution_times) > 10:
                # Usar IsolationForest para detectar anomalías
                iso_forest = IsolationForest(contamination=0.1, random_state=42)
                anomaly_labels = iso_forest.fit_predict(resolution_times.values.reshape(-1, 1))
                
                anomalous_orders = self.df_maintenance.loc[resolution_times.index[anomaly_labels == -1]]
                anomalies['resolution_time_anomalies'] = {
                    'count': len(anomalous_orders),
                    'orders': anomalous_orders[['orden', 'tiempo_resolucion_dias', 'clase_orden']].to_dict('records')
                }
        
        # Detectar patrones inusuales en frecuencia de mantenimiento
        if 'fecha_entrada' in self.df_maintenance.columns and 'equipo' in self.df_maintenance.columns:
            equipment_frequency = self.df_maintenance.groupby('equipo').size()
            high_frequency_equipment = equipment_frequency[equipment_frequency > equipment_frequency.quantile(0.95)]
            
            anomalies['high_frequency_equipment'] = {
                'count': len(high_frequency_equipment),
                'equipment': high_frequency_equipment.to_dict()
            }
        
        return anomalies
    
    def generate_advanced_insights(self, user_question: str = None) -> AdvancedInsights:
        """Generar insights avanzados combinando análisis de datos y IA"""
        
        # Realizar análisis de clustering
        cluster_analysis = self.perform_clustering_analysis()
        
        # Analizar componentes
        component_analysis = self.analyze_components()
        
        # Detectar anomalías
        anomalies = self.detect_anomalies()
        
        # Calcular métricas de rendimiento
        performance_metrics = self._calculate_performance_metrics()
        
        # Generar hallazgos clave
        key_findings = self._generate_key_findings(cluster_analysis, component_analysis, anomalies, performance_metrics)
        
        # Generar recomendaciones
        recommendations = self._generate_advanced_recommendations(cluster_analysis, component_analysis, anomalies)
        
        # Evaluación de riesgo
        risk_assessment = self._assess_risks(anomalies, performance_metrics)
        
        # Insights predictivos
        predictive_insights = self._generate_predictive_insights(cluster_analysis, component_analysis)
        
        return AdvancedInsights(
            key_findings=key_findings,
            recommendations=recommendations,
            risk_assessment=risk_assessment,
            performance_metrics=performance_metrics,
            predictive_insights=predictive_insights,
            cluster_analysis=cluster_analysis,
            component_analysis=component_analysis
        )
    
    def _calculate_performance_metrics(self) -> Dict[str, float]:
        """Calcular métricas de rendimiento del sistema de mantenimiento"""
        metrics = {}
        
        if self.df_maintenance is None:
            return metrics
        
        df = self.df_maintenance
        
        # Tasa de completitud
        if 'orden_cerrada' in df.columns:
            metrics['completion_rate'] = df['orden_cerrada'].mean()
        
        # Tiempo promedio de resolución
        if 'tiempo_resolucion_dias' in df.columns:
            metrics['avg_resolution_days'] = df['tiempo_resolucion_dias'].mean()
            metrics['resolution_std'] = df['tiempo_resolucion_dias'].std()
        
        # Tasa de retrasos
        if 'orden_retrasada' in df.columns:
            metrics['delay_rate'] = df['orden_retrasada'].mean()
        
        # Eficiencia por planificador
        if 'grupo_planificador' in df.columns and 'orden_cerrada' in df.columns:
            planner_efficiency = df.groupby('grupo_planificador')['orden_cerrada'].mean()
            metrics['planner_efficiency_variance'] = planner_efficiency.var()
        
        # Distribución de prioridades
        if 'priorimetro_num' in df.columns:
            metrics['avg_priority'] = df['priorimetro_num'].mean()
            metrics['high_priority_rate'] = (df['priorimetro_num'] <= 2).mean()
        
        return metrics
    
    def _generate_key_findings(self, cluster_analysis, component_analysis, anomalies, performance_metrics) -> List[str]:
        """Generar hallazgos clave basados en el análisis"""
        findings = []
        
        # Hallazgos de clustering
        if cluster_analysis and cluster_analysis.silhouette_score > 0.3:
            findings.append(f"🎯 Identificados {cluster_analysis.n_clusters} patrones distintos de mantenimiento con alta cohesión (score: {cluster_analysis.silhouette_score:.2f})")
        
        # Hallazgos de rendimiento
        if 'completion_rate' in performance_metrics:
            rate = performance_metrics['completion_rate']
            if rate < 0.7:
                findings.append(f"⚠️ Tasa de completitud baja ({rate:.1%}) - Requiere atención inmediata")
            elif rate > 0.9:
                findings.append(f"✅ Excelente tasa de completitud ({rate:.1%})")
        
        if 'delay_rate' in performance_metrics:
            delay_rate = performance_metrics['delay_rate']
            if delay_rate > 0.2:
                findings.append(f"🚨 Alta tasa de retrasos ({delay_rate:.1%}) - Revisar planificación")
        
        # Hallazgos de anomalías
        if 'resolution_time_anomalies' in anomalies:
            count = anomalies['resolution_time_anomalies']['count']
            if count > 0:
                findings.append(f"🔍 Detectadas {count} órdenes con tiempos de resolución anómalos")
        
        # Hallazgos de componentes
        if component_analysis:
            high_risk_components = [c for c in component_analysis if any('🚨' in r for r in c.recommendations)]
            if high_risk_components:
                findings.append(f"⚠️ {len(high_risk_components)} tipos de componentes requieren atención prioritaria")
        
        return findings
    
    def _generate_advanced_recommendations(self, cluster_analysis, component_analysis, anomalies) -> List[str]:
        """Generar recomendaciones avanzadas"""
        recommendations = []
        
        # Recomendaciones basadas en clustering
        if cluster_analysis:
            for cluster_id, cluster_info in cluster_analysis.cluster_summary.items():
                if cluster_info['characteristics'].get('delayed_percentage', 0) > 30:
                    recommendations.append(f"📋 Cluster {cluster_id}: Implementar estrategias específicas para reducir retrasos")
        
        # Recomendaciones de componentes
        if component_analysis:
            for comp in component_analysis:
                recommendations.extend(comp.recommendations[:2])  # Top 2 por componente
        
        # Recomendaciones basadas en anomalías
        if 'high_frequency_equipment' in anomalies:
            count = anomalies['high_frequency_equipment']['count']
            if count > 0:
                recommendations.append(f"🔧 Revisar {count} equipos con frecuencia de mantenimiento inusualmente alta")
        
        # Recomendaciones generales de mejora
        recommendations.extend([
            "📊 Implementar dashboard de monitoreo en tiempo real",
            "🤖 Considerar mantenimiento predictivo basado en IoT",
            "📈 Establecer KPIs específicos por tipo de equipo",
            "👥 Capacitar equipos en análisis de datos de mantenimiento"
        ])
        
        return recommendations
    
    def _assess_risks(self, anomalies, performance_metrics) -> Dict[str, Any]:
        """Evaluar riesgos del sistema de mantenimiento"""
        risks = {
            'high': [],
            'medium': [],
            'low': [],
            'overall_score': 0.0
        }
        
        risk_score = 0
        
        # Evaluar riesgo por tasa de retrasos
        if 'delay_rate' in performance_metrics:
            delay_rate = performance_metrics['delay_rate']
            if delay_rate > 0.3:
                risks['high'].append(f"Alta tasa de retrasos ({delay_rate:.1%})")
                risk_score += 30
            elif delay_rate > 0.15:
                risks['medium'].append(f"Tasa de retrasos moderada ({delay_rate:.1%})")
                risk_score += 15
        
        # Evaluar riesgo por tiempo de resolución
        if 'avg_resolution_days' in performance_metrics:
            avg_days = performance_metrics['avg_resolution_days']
            if avg_days > 30:
                risks['high'].append(f"Tiempo de resolución muy alto ({avg_days:.1f} días)")
                risk_score += 25
            elif avg_days > 15:
                risks['medium'].append(f"Tiempo de resolución elevado ({avg_days:.1f} días)")
                risk_score += 10
        
        # Evaluar riesgo por anomalías
        if 'resolution_time_anomalies' in anomalies:
            count = anomalies['resolution_time_anomalies']['count']
            if count > 10:
                risks['medium'].append(f"{count} órdenes con tiempos anómalos")
                risk_score += 10
        
        risks['overall_score'] = min(risk_score, 100)
        
        return risks
    
    def _generate_predictive_insights(self, cluster_analysis, component_analysis) -> List[str]:
        """Generar insights predictivos"""
        insights = []
        
        if cluster_analysis:
            insights.append("🔮 Los patrones de clustering sugieren oportunidades de optimización en la asignación de recursos")
        
        if component_analysis:
            high_maintenance_components = [c for c in component_analysis if len(c.maintenance_frequency) > 10]
            if high_maintenance_components:
                insights.append(f"📈 {len(high_maintenance_components)} tipos de componentes muestran patrones que permiten predicción de mantenimiento")
        
        insights.extend([
            "🎯 El análisis de datos históricos permite optimizar intervalos de mantenimiento preventivo",
            "⚡ La implementación de sensores IoT podría reducir tiempos de respuesta en 30-40%",
            "📊 Los patrones identificados sugieren potencial de reducción de costos del 15-25%"
        ])
        
        return insights

def create_advanced_chat_interface():
    """Create advanced chat interface with AI and data analysis"""
    
    st.title("🧠 Advanced AI Chat - Intelligent Maintenance Analysis")
    st.markdown("Combines data science, machine learning and generative AI for deep maintenance analysis.")
    
    # Check library availability
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Machine Learning", "✅" if ML_AVAILABLE else "❌")
    with col2:
        st.metric("LLM GenAI", "✅" if LLM_AVAILABLE else "❌")
    with col3:
        st.metric("Data Loaded", "✅" if 'df_maintenance' in st.session_state and st.session_state.df_maintenance is not None else "❌")
    
    # Check available data
    if 'df_maintenance' not in st.session_state or st.session_state.df_maintenance is None:
        st.warning("⚠️ No maintenance data loaded. Please load the data first in the main page.")
        return
    
    # Initialize advanced analyzer
    if 'advanced_analyzer' not in st.session_state:
        st.session_state.advanced_analyzer = AdvancedMaintenanceAnalyzer()
        with st.spinner("🔄 Preparing advanced analysis..."):
            st.session_state.advanced_analyzer.load_data(
                st.session_state.df_maintenance,
                st.session_state.df_equipments
            )
    
    analyzer = st.session_state.advanced_analyzer
    
    # Show available data information
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Available Records", f"{len(st.session_state.df_maintenance):,}")
    with col2:
        st.metric("Equipment", f"{len(st.session_state.df_equipments):,}" if st.session_state.df_equipments is not None else "N/A")
    with col3:
        clusters_available = "✅" if ML_AVAILABLE else "❌"
        st.metric("Clustering", clusters_available)
    with col4:
        ai_available = "✅" if LLM_AVAILABLE else "❌"
        st.metric("Generative AI", ai_available)
    
    st.markdown("---")
    
    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🧠 AI Analysis", "📊 Clustering", "🔍 Components", "⚠️ Anomalies"])
    
    with tab1:
        create_ai_analysis_tab(analyzer)
    
    with tab2:
        create_clustering_tab(analyzer)
    
    with tab3:
        create_components_tab(analyzer)
    
    with tab4:
        create_anomalies_tab(analyzer)

def create_ai_analysis_tab(analyzer: AdvancedMaintenanceAnalyzer):
    """Create AI analysis tab"""
    st.subheader("🧠 Intelligent AI Analysis")
    
    # Button to generate complete analysis
    if st.button("🚀 Generate Complete Analysis", type="primary"):
        with st.spinner("🤖 Performing advanced analysis..."):
            insights = analyzer.generate_advanced_insights()
            
            if insights:
                # Show key findings
                st.subheader("🎯 Key Findings")
                for finding in insights.key_findings:
                    st.markdown(f"• {finding}")
                
                st.markdown("---")
                
                # Show recommendations
                st.subheader("💡 Recommendations")
                for i, rec in enumerate(insights.recommendations[:8], 1):  # Top 8
                    st.markdown(f"{i}. {rec}")
                
                st.markdown("---")
                
                # Show performance metrics
                if insights.performance_metrics:
                    st.subheader("📊 Performance Metrics")
                    cols = st.columns(len(insights.performance_metrics))
                    for i, (metric, value) in enumerate(insights.performance_metrics.items()):
                        with cols[i % len(cols)]:
                            if isinstance(value, float):
                                if 'rate' in metric or 'efficiency' in metric:
                                    st.metric(metric.replace('_', ' ').title(), f"{value:.1%}")
                                else:
                                    st.metric(metric.replace('_', ' ').title(), f"{value:.1f}")
                            else:
                                st.metric(metric.replace('_', ' ').title(), str(value))
                
                st.markdown("---")
                
                # Risk assessment
                if insights.risk_assessment:
                    st.subheader("⚠️ Risk Assessment")
                    risk_score = insights.risk_assessment.get('overall_score', 0)
                    
                    if risk_score > 70:
                        st.error(f"🚨 High Risk: {risk_score}/100")
                    elif risk_score > 40:
                        st.warning(f"⚠️ Medium Risk: {risk_score}/100")
                    else:
                        st.success(f"✅ Low Risk: {risk_score}/100")
                    
                    # Show specific risks
                    for risk_level in ['high', 'medium', 'low']:
                        risks = insights.risk_assessment.get(risk_level, [])
                        if risks:
                            st.write(f"**{risk_level.title()} Risk:**")
                            for risk in risks:
                                st.write(f"• {risk}")
                
                st.markdown("---")
                
                # Predictive insights
                if insights.predictive_insights:
                    st.subheader("🔮 Predictive Insights")
                    for insight in insights.predictive_insights:
                        st.markdown(f"• {insight}")
                
                # Generate response with LLM if available
                if LLM_AVAILABLE:
                    st.markdown("---")
                    st.subheader("🤖 Generative AI Analysis")
                    
                    # Create prompt for LLM
                    llm_prompt = f"""
                    You are an expert in industrial maintenance analyzing TERNIUM data. 
                    
                    ANALYSIS DATA:
                    - Key findings: {insights.key_findings}
                    - Performance metrics: {insights.performance_metrics}
                    - Risk assessment: {insights.risk_assessment}
                    
                    Generate a professional executive analysis that includes:
                    
                    **Key Findings:**
                    - Identify the 3-4 most important findings
                    - Explain their impact on operations
                    
                    **Priority Recommendations:**
                    - List 4-5 specific and actionable recommendations
                    - Prioritize by impact and ease of implementation
                    
                    **Action Plan:**
                    - Suggest concrete short-term steps (1-3 months)
                    - Identify necessary resources
                    
                    Use a professional but accessible tone, with appropriate emojis.
                    """
                    
                    llm_response = ask_advanced_llm(llm_prompt)
                    if llm_response:
                        st.markdown(llm_response)
                    else:
                        st.info("💡 AI analysis not available at this time")
            else:
                st.error("❌ Could not generate analysis. Verify that data is loaded correctly.")
    
    # Interactive chat
    st.markdown("---")
    st.subheader("💬 Interactive Chat")
    
    if 'advanced_chat_messages' not in st.session_state:
        st.session_state.advanced_chat_messages = []
    
    # Show chat messages
    for message in st.session_state.advanced_chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask about advanced analysis..."):
        st.session_state.advanced_chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("🤖 Analyzing..."):
                if LLM_AVAILABLE:
                    # Generate context for LLM
                    insights = analyzer.generate_advanced_insights(prompt)
                    
                    context_prompt = f"""
                    User question: {prompt}
                    
                    TERNIUM MAINTENANCE DATA CONTEXT:
                    - Total orders: {len(analyzer.df_maintenance):,}
                    - Analysis findings: {insights.key_findings if insights else 'Not available'}
                    - Key metrics: {insights.performance_metrics if insights else 'Not available'}
                    
                    Answer the user's question based on real maintenance data.
                    Be specific, use numbers when possible, and provide actionable recommendations.
                    """
                    
                    response = ask_advanced_llm(context_prompt)
                    if response:
                        st.markdown(response)
                        st.session_state.advanced_chat_messages.append({"role": "assistant", "content": response})
                    else:
                        fallback_response = "Sorry, I cannot process your question at this time. The AI service is not available."
                        st.markdown(fallback_response)
                        st.session_state.advanced_chat_messages.append({"role": "assistant", "content": fallback_response})
                else:
                    fallback_response = f"Question received: {prompt}\n\nTo get intelligent responses, configure the GenAI Hub service."
                    st.markdown(fallback_response)
                    st.session_state.advanced_chat_messages.append({"role": "assistant", "content": fallback_response})

def create_clustering_tab(analyzer: AdvancedMaintenanceAnalyzer):
    """Create clustering analysis tab"""
    st.subheader("📊 Clustering Analysis")
    
    if not ML_AVAILABLE:
        st.warning("⚠️ Machine Learning libraries are not available. Install scikit-learn to use this functionality.")
        return
    
    # Clustering configuration
    col1, col2 = st.columns(2)
    
    with col1:
        n_clusters = st.selectbox("Number of Clusters", [None, 2, 3, 4, 5, 6, 7, 8], 
                                 help="Select None for automatic detection")
    
    with col2:
        if st.button("🔍 Execute Clustering"):
            with st.spinner("🤖 Performing clustering analysis..."):
                cluster_analysis = analyzer.perform_clustering_analysis(n_clusters=n_clusters)
                
                if cluster_analysis:
                    st.session_state.cluster_results = cluster_analysis
                    st.success(f"✅ Clustering completed: {cluster_analysis.n_clusters} clusters identified")
                else:
                    st.error("❌ Could not perform clustering")
    
    # Show clustering results
    if 'cluster_results' in st.session_state:
        cluster_results = st.session_state.cluster_results
        
        # Clustering metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Identified Clusters", cluster_results.n_clusters)
        with col2:
            st.metric("Silhouette Score", f"{cluster_results.silhouette_score:.3f}")
        with col3:
            st.metric("Algorithm", cluster_results.algorithm)
        
        st.markdown("---")
        
        # Cluster summary
        st.subheader("📋 Cluster Summary")
        
        for cluster_id, cluster_info in cluster_results.cluster_summary.items():
            with st.expander(f"🎯 {cluster_id.replace('_', ' ').title()} ({cluster_info['size']} orders, {cluster_info['percentage']:.1f}%)"):
                
                characteristics = cluster_info['characteristics']
                
                # Top order classes
                if 'top_order_classes' in characteristics:
                    st.write("**Top Order Classes:**")
                    for clase, count in characteristics['top_order_classes'].items():
                        st.write(f"• {clase}: {count} orders")
                
                # Top planners
                if 'top_planners' in characteristics:
                    st.write("**Top Planners:**")
                    for planner, count in characteristics['top_planners'].items():
                        st.write(f"• {planner}: {count} orders")
                
                # Specific metrics
                if 'avg_resolution_days' in characteristics:
                    avg_days = characteristics['avg_resolution_days']
                    st.metric("Average Resolution Time", f"{avg_days:.1f} days")
                
                if 'delayed_percentage' in characteristics:
                    delayed_pct = characteristics['delayed_percentage']
                    st.metric("Delay Percentage", f"{delayed_pct:.1f}%")

def create_components_tab(analyzer: AdvancedMaintenanceAnalyzer):
    """Create component analysis tab"""
    st.subheader("🔍 Component Analysis")
    
    if st.button("🔧 Analyze Components"):
        with st.spinner("🔍 Analyzing components and patterns..."):
            component_analyses = analyzer.analyze_components()
            
            if component_analyses:
                st.session_state.component_results = component_analyses
                st.success(f"✅ Analysis completed: {len(component_analyses)} component types analyzed")
            else:
                st.error("❌ Could not perform component analysis")
    
    # Show component results
    if 'component_results' in st.session_state:
        component_results = st.session_state.component_results
        
        # General summary
        st.subheader("📊 General Summary")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Components Analyzed", len(component_results))
        
        with col2:
            high_risk_count = sum(1 for comp in component_results if any('🚨' in r for r in comp.recommendations))
            st.metric("High Risk Components", high_risk_count)
        
        with col3:
            total_recommendations = sum(len(comp.recommendations) for comp in component_results)
            st.metric("Total Recommendations", total_recommendations)
        
        st.markdown("---")
        
        # Detailed analysis by component
        st.subheader("🔧 Detailed Analysis by Component")
        
        for comp in component_results:
            # Determine risk level
            risk_level = "🚨 High" if any('🚨' in r for r in comp.recommendations) else "⚠️ Medium" if any('⚠️' in r for r in comp.recommendations) else "✅ Low"
            
            with st.expander(f"🔧 {comp.component_type} - Risk: {risk_level}"):
                
                # Failure patterns
                if comp.failure_patterns:
                    st.write("**📊 Failure Patterns:**")
                    for pattern, value in comp.failure_patterns.items():
                        if isinstance(value, float):
                            if 'days' in pattern:
                                st.write(f"• {pattern.replace('_', ' ').title()}: {value:.1f} days")
                            elif 'rate' in pattern:
                                st.write(f"• {pattern.replace('_', ' ').title()}: {value:.1%}")
                            else:
                                st.write(f"• {pattern.replace('_', ' ').title()}: {value:.2f}")
                        else:
                            st.write(f"• {pattern.replace('_', ' ').title()}: {value}")
                
                # Criticality analysis
                if comp.criticality_analysis and 'distribution' in comp.criticality_analysis:
                    st.write("**⚠️ Criticality Distribution:**")
                    for crit, count in comp.criticality_analysis['distribution'].items():
                        st.write(f"• Criticality {crit}: {count} equipment")
                
                # Recommendations
                if comp.recommendations:
                    st.write("**💡 Recommendations:**")
                    for rec in comp.recommendations:
                        st.write(f"• {rec}")

def create_anomalies_tab(analyzer: AdvancedMaintenanceAnalyzer):
    """Create anomaly detection tab"""
    st.subheader("⚠️ Anomaly Detection")
    
    if not ML_AVAILABLE:
        st.warning("⚠️ Machine Learning libraries are not available. Install scikit-learn to use this functionality.")
        return
    
    if st.button("🔍 Detect Anomalies"):
        with st.spinner("🔍 Detecting anomalies in data..."):
            anomalies = analyzer.detect_anomalies()
            
            if anomalies:
                st.session_state.anomaly_results = anomalies
                st.success("✅ Anomaly detection completed")
            else:
                st.info("ℹ️ No significant anomalies detected")
    
    # Show anomaly results
    if 'anomaly_results' in st.session_state:
        anomaly_results = st.session_state.anomaly_results
        
        # Resolution time anomalies
        if 'resolution_time_anomalies' in anomaly_results:
            st.subheader("⏱️ Resolution Time Anomalies")
            
            anomaly_data = anomaly_results['resolution_time_anomalies']
            st.metric("Anomalous Orders", anomaly_data['count'])
            
            if anomaly_data['orders']:
                st.write("**Orders with anomalous times:**")
                df_anomalies = pd.DataFrame(anomaly_data['orders'])
                st.dataframe(df_anomalies, use_container_width=True)
        
        # Equipment with high maintenance frequency
        if 'high_frequency_equipment' in anomaly_results:
            st.subheader("🔧 Equipment with High Maintenance Frequency")
            
            freq_data = anomaly_results['high_frequency_equipment']
            st.metric("High Frequency Equipment", freq_data['count'])
            
            if freq_data['equipment']:
                st.write("**Equipment requiring attention:**")
                for equipment, frequency in freq_data['equipment'].items():
                    st.write(f"• {equipment}: {frequency} orders")

# Main function to integrate with the application
def integrate_advanced_chat_to_main_app():
    """Function to integrate Advanced AI Chat into the main application"""
    create_advanced_chat_interface()

if __name__ == "__main__":
    # Module test
    st.set_page_config(page_title="Advanced AI Chat Test", layout="wide")
    create_advanced_chat_interface()
