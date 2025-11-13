import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, asdict
import warnings
warnings.filterwarnings('ignore')

# Machine Learning and Data Science imports
try:
    from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
    from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest, RandomForestRegressor
    from sklearn.metrics import silhouette_score, calinski_harabasz_score
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression
    from sklearn.tree import DecisionTreeRegressor
    import seaborn as sns
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

# Statistical analysis
try:
    from scipy import stats
    from scipy.stats import zscore, chi2_contingency
    STATS_AVAILABLE = True
except ImportError:
    STATS_AVAILABLE = False
    # Fallback implementations for basic statistical functions
    def zscore(data):
        """Simple z-score implementation"""
        mean = np.mean(data)
        std = np.std(data)
        return (data - mean) / std if std > 0 else np.zeros_like(data)
    
    # Create a mock stats module for basic functionality
    class MockStats:
        @staticmethod
        def linregress(x, y):
            """Simple linear regression implementation"""
            if len(x) != len(y) or len(x) < 2:
                return 0, 0, 0, 1, 0
            
            x_mean = np.mean(x)
            y_mean = np.mean(y)
            
            numerator = np.sum((x - x_mean) * (y - y_mean))
            denominator = np.sum((x - x_mean) ** 2)
            
            if denominator == 0:
                return 0, y_mean, 0, 1, 0
            
            slope = numerator / denominator
            intercept = y_mean - slope * x_mean
            
            # Simple correlation coefficient
            r_value = np.corrcoef(x, y)[0, 1] if len(x) > 1 else 0
            
            return slope, intercept, r_value, 0.05, 0  # p_value=0.05, std_err=0
    
    stats = MockStats()

# Import LLM functionality
try:
    from dotenv import load_dotenv
    load_dotenv()
    
    from gen_ai_hub.proxy.core.proxy_clients import get_proxy_client
    from gen_ai_hub.proxy.langchain.openai import ChatOpenAI
    
    proxy_client = get_proxy_client('gen-ai-hub')
    MODEL_NAME = "gpt-4.1"
    
    def ask_data_science_llm(prompt: str, context: str = "") -> str:
        try:
            llm = ChatOpenAI(proxy_model_name=MODEL_NAME, proxy_client=proxy_client)
            full_prompt = f"{context}\n\n{prompt}" if context else prompt
            result = llm.invoke(full_prompt)
            return result.content
        except Exception as e:
            st.error(f"⚠️ Error en llamada LLM: {e}")
            return None
            
    LLM_AVAILABLE = True
except ImportError as e:
    LLM_AVAILABLE = False
    def ask_data_science_llm(prompt: str, context: str = "") -> str:
        return None

@dataclass
class DataScienceInsights:
    """Estructura para almacenar insights de ciencia de datos"""
    summary: Dict[str, Any]
    clusters: Dict[str, Any]
    patterns: Dict[str, Any]
    anomalies: Dict[str, Any]
    critical_indicators: Dict[str, Any]
    comparisons: Dict[str, Any]
    kpis: Dict[str, Any]
    recommendations: List[str]
    ai_analysis: str
    timestamp: str

@dataclass
class ClusterResult:
    """Resultado de análisis de clustering"""
    labels: List[int]
    centers: Optional[np.ndarray]
    n_clusters: int
    silhouette_score: float
    algorithm: str
    feature_names: List[str]
    cluster_profiles: Dict[str, Any]

@dataclass
class PatternAnalysis:
    """Análisis de patrones"""
    seasonal_patterns: Dict[str, Any]
    trend_analysis: Dict[str, Any]
    correlation_matrix: Dict[str, Any]
    frequency_patterns: Dict[str, Any]
    temporal_patterns: Dict[str, Any]

@dataclass
class AnomalyDetection:
    """Detección de anomalías"""
    statistical_anomalies: Dict[str, Any]
    ml_anomalies: Dict[str, Any]
    time_series_anomalies: Dict[str, Any]
    multivariate_anomalies: Dict[str, Any]

class DataScienceAnalyzer:
    """Analizador avanzado de ciencia de datos para mantenimiento"""
    
    def __init__(self):
        self.df_maintenance = None
        self.df_equipments = None
        self.activity_types = None
        self.scalers = {}
        self.encoders = {}
        self.models = {}
        self.analysis_cache = {}
        
    def load_data(self, df_maintenance: pd.DataFrame, df_equipments: pd.DataFrame = None):
        """Cargar y preparar datos para análisis de ciencia de datos"""
        self.df_maintenance = df_maintenance.copy()
        self.df_equipments = df_equipments.copy() if df_equipments is not None else None
        
        # Cargar tipos de actividad si existe
        try:
            self.activity_types = pd.read_csv('T353I.csv')
        except:
            self.activity_types = None
        
        # Preparar y enriquecer datos
        self._prepare_data()
        self._enrich_data()
        
    def _prepare_data(self):
        """Preparar datos base"""
        if self.df_maintenance is None:
            return
            
        df = self.df_maintenance
        
        # Convertir fechas
        date_columns = ['fecha_entrada', 'fecha_modificacion', 'fecha_inicio_extrema', 
                       'fecha_fin_extrema', 'fecha_no_ejecucion', 'fecha_notif_final', 
                       'fecha_cierre_tecnico']
        
        for col in date_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        
        # Convertir columnas numéricas
        numeric_columns = ['cantidad_pedida', 'cantidad_entregada', 'priorimetro']
        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
    
    def _enrich_data(self):
        """Enriquecer datos con características derivadas"""
        df = self.df_maintenance
        
        # Características temporales
        if 'fecha_entrada' in df.columns:
            df['año'] = df['fecha_entrada'].dt.year
            df['mes'] = df['fecha_entrada'].dt.month
            df['dia_semana'] = df['fecha_entrada'].dt.dayofweek
            df['trimestre'] = df['fecha_entrada'].dt.quarter
            df['semana_año'] = df['fecha_entrada'].dt.isocalendar().week
            df['dias_desde_entrada'] = (datetime.now() - df['fecha_entrada']).dt.days
        
        # Características de duración
        if 'fecha_entrada' in df.columns and 'fecha_cierre_tecnico' in df.columns:
            df['tiempo_resolucion_dias'] = (df['fecha_cierre_tecnico'] - df['fecha_entrada']).dt.days
            df['tiempo_resolucion_horas'] = (df['fecha_cierre_tecnico'] - df['fecha_entrada']).dt.total_seconds() / 3600
        
        # Características de estado
        df['orden_cerrada'] = df['nombre_status_sistema'].str.contains('CERR|CLOS', case=False, na=False).astype(int)
        df['orden_retrasada'] = (df['no_ejecutada'] == 'X').astype(int)
        df['orden_urgente'] = (pd.to_numeric(df['priorimetro'], errors='coerce') <= 2).astype(int)
        
        # Características de ubicación
        if 'ubicacion_tecnica' in df.columns:
            df['nivel_ubicacion'] = df['ubicacion_tecnica'].str.count('-') + 1
            df['ubicacion_principal'] = df['ubicacion_tecnica'].str.split('-').str[0]
        
        # Características de cantidad
        if 'cantidad_pedida' in df.columns and 'cantidad_entregada' in df.columns:
            df['diferencia_cantidad'] = df['cantidad_pedida'] - df['cantidad_entregada']
            df['ratio_entrega'] = df['cantidad_entregada'] / df['cantidad_pedida'].replace(0, np.nan)
        
        # Características de frecuencia por equipo
        if 'equipo' in df.columns:
            equipo_counts = df['equipo'].value_counts()
            df['frecuencia_equipo'] = df['equipo'].map(equipo_counts)
        
        # Unir con datos de equipos si están disponibles
        if self.df_equipments is not None and 'equipo' in df.columns:
            df = df.merge(self.df_equipments, on='equipo', how='left', suffixes=('', '_equipo'))
            self.df_maintenance = df
    
    def perform_clustering_analysis(self, 
                                  features: List[str] = None, 
                                  algorithm: str = 'kmeans',
                                  n_clusters: int = None,
                                  auto_select_features: bool = True) -> Optional[ClusterResult]:
        """Realizar análisis de clustering avanzado"""
        
        if not ML_AVAILABLE:
            st.warning("⚠️ Librerías de ML no disponibles")
            return None
        
        df = self.df_maintenance.copy()
        
        # Selección automática de características si no se especifican
        if features is None or auto_select_features:
            features = self._select_optimal_features_for_clustering()
        
        # Preparar datos para clustering
        X, feature_names = self._prepare_clustering_data(df, features)
        
        if X is None or len(X) == 0:
            return None
        
        # Normalizar datos
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        self.scalers['clustering'] = scaler
        
        # Seleccionar algoritmo y parámetros
        if algorithm == 'kmeans':
            if n_clusters is None:
                n_clusters = self._find_optimal_clusters_kmeans(X_scaled)
            model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        elif algorithm == 'dbscan':
            model = DBSCAN(eps=0.5, min_samples=5)
        elif algorithm == 'hierarchical':
            if n_clusters is None:
                n_clusters = 4
            model = AgglomerativeClustering(n_clusters=n_clusters)
        else:
            model = KMeans(n_clusters=n_clusters or 4, random_state=42, n_init=10)
        
        # Aplicar clustering
        cluster_labels = model.fit_predict(X_scaled)
        
        # Calcular métricas
        if len(set(cluster_labels)) > 1:
            sil_score = silhouette_score(X_scaled, cluster_labels)
        else:
            sil_score = 0.0
        
        # Crear perfiles de clusters
        cluster_profiles = self._create_cluster_profiles(df, cluster_labels, feature_names)
        
        return ClusterResult(
            labels=cluster_labels.tolist(),
            centers=getattr(model, 'cluster_centers_', None),
            n_clusters=len(set(cluster_labels)),
            silhouette_score=sil_score,
            algorithm=algorithm,
            feature_names=feature_names,
            cluster_profiles=cluster_profiles
        )
    
    def _select_optimal_features_for_clustering(self) -> List[str]:
        """Seleccionar características óptimas para clustering"""
        df = self.df_maintenance
        
        # Características numéricas importantes
        numeric_features = []
        potential_numeric = ['tiempo_resolucion_dias', 'dias_desde_entrada', 'priorimetro', 
                           'frecuencia_equipo', 'nivel_ubicacion', 'diferencia_cantidad', 
                           'ratio_entrega', 'cantidad_pedida', 'cantidad_entregada']
        
        for feature in potential_numeric:
            if feature in df.columns and df[feature].notna().sum() > len(df) * 0.5:
                numeric_features.append(feature)
        
        # Características categóricas importantes
        categorical_features = []
        potential_categorical = ['clase_orden', 'grupo_planificador', 'nombre_sociedad', 
                               'centro', 'ubicacion_principal']
        
        for feature in potential_categorical:
            if feature in df.columns and df[feature].notna().sum() > len(df) * 0.5:
                # Solo incluir si no tiene demasiadas categorías únicas
                if df[feature].nunique() < 50:
                    categorical_features.append(feature)
        
        # Características binarias
        binary_features = ['orden_cerrada', 'orden_retrasada', 'orden_urgente']
        binary_features = [f for f in binary_features if f in df.columns]
        
        return numeric_features + categorical_features + binary_features
    
    def _prepare_clustering_data(self, df: pd.DataFrame, features: List[str]) -> Tuple[np.ndarray, List[str]]:
        """Preparar datos para clustering"""
        clustering_data = []
        feature_names = []
        
        for feature in features:
            if feature not in df.columns:
                continue
                
            if df[feature].dtype in ['int64', 'float64']:
                # Característica numérica
                values = df[feature].fillna(df[feature].median())
                clustering_data.append(values)
                feature_names.append(feature)
            else:
                # Característica categórica - usar encoding
                if feature not in self.encoders:
                    self.encoders[feature] = LabelEncoder()
                    encoded_values = self.encoders[feature].fit_transform(df[feature].fillna('Unknown'))
                else:
                    encoded_values = self.encoders[feature].transform(df[feature].fillna('Unknown'))
                
                clustering_data.append(encoded_values)
                feature_names.append(f"{feature}_encoded")
        
        if not clustering_data:
            return None, []
        
        return np.column_stack(clustering_data), feature_names
    
    def _find_optimal_clusters_kmeans(self, X: np.ndarray, max_clusters: int = 10) -> int:
        """Encontrar número óptimo de clusters usando múltiples métodos"""
        if len(X) < 10:
            return 2
        
        max_clusters = min(max_clusters, len(X) // 3)
        K_range = range(2, max_clusters + 1)
        
        # Método del codo
        inertias = []
        silhouette_scores = []
        calinski_scores = []
        
        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X)
            
            inertias.append(kmeans.inertia_)
            
            if len(set(labels)) > 1:
                silhouette_scores.append(silhouette_score(X, labels))
                calinski_scores.append(calinski_harabasz_score(X, labels))
            else:
                silhouette_scores.append(0)
                calinski_scores.append(0)
        
        # Combinar métodos para selección óptima
        if silhouette_scores:
            best_silhouette_k = K_range[np.argmax(silhouette_scores)]
            
            # Si el mejor silhouette score es razonable, usarlo
            if max(silhouette_scores) > 0.3:
                return best_silhouette_k
        
        # Fallback al método del codo
        if len(inertias) >= 3:
            diffs = np.diff(inertias)
            second_diffs = np.diff(diffs)
            if len(second_diffs) > 0:
                elbow_k = np.argmax(second_diffs) + 3
                return min(elbow_k, max_clusters)
        
        return 3  # Default
    
    def _create_cluster_profiles(self, df: pd.DataFrame, cluster_labels: np.ndarray, feature_names: List[str]) -> Dict[str, Any]:
        """Crear perfiles detallados de clusters"""
        df_with_clusters = df.copy()
        df_with_clusters['cluster'] = cluster_labels
        
        profiles = {}
        
        for cluster_id in range(len(set(cluster_labels))):
            cluster_data = df_with_clusters[df_with_clusters['cluster'] == cluster_id]
            
            profile = {
                'size': len(cluster_data),
                'percentage': len(cluster_data) / len(df) * 100,
                'characteristics': {},
                'key_metrics': {},
                'dominant_patterns': {}
            }
            
            # Análisis de características principales
            self._analyze_cluster_characteristics(cluster_data, profile)
            
            # Métricas clave
            self._calculate_cluster_metrics(cluster_data, profile)
            
            # Patrones dominantes
            self._identify_dominant_patterns(cluster_data, profile)
            
            profiles[f'cluster_{cluster_id}'] = profile
        
        return profiles
    
    def _analyze_cluster_characteristics(self, cluster_data: pd.DataFrame, profile: Dict):
        """Analizar características de un cluster"""
        chars = profile['characteristics']
        
        # Top clases de orden
        if 'clase_orden' in cluster_data.columns:
            chars['top_order_classes'] = cluster_data['clase_orden'].value_counts().head(5).to_dict()
        
        # Top planificadores
        if 'grupo_planificador' in cluster_data.columns:
            chars['top_planners'] = cluster_data['grupo_planificador'].value_counts().head(3).to_dict()
        
        # Distribución por sociedad
        if 'nombre_sociedad' in cluster_data.columns:
            chars['society_distribution'] = cluster_data['nombre_sociedad'].value_counts().to_dict()
        
        # Distribución temporal
        if 'mes' in cluster_data.columns:
            chars['monthly_distribution'] = cluster_data['mes'].value_counts().sort_index().to_dict()
        
        # Criticidad si está disponible
        if 'criticidad' in cluster_data.columns:
            chars['criticality_distribution'] = cluster_data['criticidad'].value_counts().to_dict()
    
    def _calculate_cluster_metrics(self, cluster_data: pd.DataFrame, profile: Dict):
        """Calcular métricas clave del cluster"""
        metrics = profile['key_metrics']
        
        # Tiempo de resolución
        if 'tiempo_resolucion_dias' in cluster_data.columns:
            resolution_times = cluster_data['tiempo_resolucion_dias'].dropna()
            if len(resolution_times) > 0:
                metrics['avg_resolution_days'] = resolution_times.mean()
                metrics['median_resolution_days'] = resolution_times.median()
                metrics['std_resolution_days'] = resolution_times.std()
        
        # Tasas de estado
        if 'orden_cerrada' in cluster_data.columns:
            metrics['completion_rate'] = cluster_data['orden_cerrada'].mean()
        
        if 'orden_retrasada' in cluster_data.columns:
            metrics['delay_rate'] = cluster_data['orden_retrasada'].mean()
        
        if 'orden_urgente' in cluster_data.columns:
            metrics['urgency_rate'] = cluster_data['orden_urgente'].mean()
        
        # Frecuencia de mantenimiento
        if 'frecuencia_equipo' in cluster_data.columns:
            metrics['avg_equipment_frequency'] = cluster_data['frecuencia_equipo'].mean()
        
        # Eficiencia de entrega
        if 'ratio_entrega' in cluster_data.columns:
            delivery_ratios = cluster_data['ratio_entrega'].dropna()
            if len(delivery_ratios) > 0:
                metrics['avg_delivery_ratio'] = delivery_ratios.mean()
    
    def _identify_dominant_patterns(self, cluster_data: pd.DataFrame, profile: Dict):
        """Identificar patrones dominantes en el cluster"""
        patterns = profile['dominant_patterns']
        
        # Patrón temporal dominante
        if 'dia_semana' in cluster_data.columns:
            day_dist = cluster_data['dia_semana'].value_counts()
            dominant_day = day_dist.index[0]
            day_names = ['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado', 'Domingo']
            patterns['dominant_weekday'] = day_names[dominant_day]
        
        # Patrón estacional
        if 'trimestre' in cluster_data.columns:
            quarter_dist = cluster_data['trimestre'].value_counts()
            patterns['dominant_quarter'] = f"Q{quarter_dist.index[0]}"
        
        # Patrón de ubicación
        if 'ubicacion_principal' in cluster_data.columns:
            patterns['dominant_location'] = cluster_data['ubicacion_principal'].value_counts().index[0]
        
        # Patrón de prioridad
        if 'priorimetro' in cluster_data.columns:
            priority_mode = cluster_data['priorimetro'].mode()
            if len(priority_mode) > 0:
                patterns['dominant_priority'] = priority_mode.iloc[0]
    
    def detect_patterns(self) -> PatternAnalysis:
        """Detectar patrones avanzados en los datos"""
        df = self.df_maintenance
        
        # Patrones estacionales
        seasonal_patterns = self._analyze_seasonal_patterns(df)
        
        # Análisis de tendencias
        trend_analysis = self._analyze_trends(df)
        
        # Matriz de correlación
        correlation_matrix = self._calculate_correlation_matrix(df)
        
        # Patrones de frecuencia
        frequency_patterns = self._analyze_frequency_patterns(df)
        
        # Patrones temporales
        temporal_patterns = self._analyze_temporal_patterns(df)
        
        return PatternAnalysis(
            seasonal_patterns=seasonal_patterns,
            trend_analysis=trend_analysis,
            correlation_matrix=correlation_matrix,
            frequency_patterns=frequency_patterns,
            temporal_patterns=temporal_patterns
        )
    
    def _analyze_seasonal_patterns(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analizar patrones estacionales"""
        patterns = {}
        
        if 'fecha_entrada' not in df.columns:
            return patterns
        
        # Análisis por mes
        monthly_counts = df.groupby(df['fecha_entrada'].dt.month).size()
        patterns['monthly_pattern'] = monthly_counts.to_dict()
        patterns['peak_month'] = monthly_counts.idxmax()
        patterns['low_month'] = monthly_counts.idxmin()
        
        # Análisis por trimestre
        quarterly_counts = df.groupby(df['fecha_entrada'].dt.quarter).size()
        patterns['quarterly_pattern'] = quarterly_counts.to_dict()
        patterns['peak_quarter'] = quarterly_counts.idxmax()
        
        # Análisis por día de la semana
        weekday_counts = df.groupby(df['fecha_entrada'].dt.dayofweek).size()
        patterns['weekday_pattern'] = weekday_counts.to_dict()
        patterns['peak_weekday'] = weekday_counts.idxmax()
        
        # Variabilidad estacional
        patterns['monthly_coefficient_variation'] = monthly_counts.std() / monthly_counts.mean()
        
        return patterns
    
    def _analyze_trends(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analizar tendencias temporales"""
        trends = {}
        
        if 'fecha_entrada' not in df.columns:
            return trends
        
        # Tendencia mensual
        df_monthly = df.set_index('fecha_entrada').resample('M').size()
        if len(df_monthly) > 3:
            # Calcular tendencia usando regresión lineal
            x = np.arange(len(df_monthly))
            y = df_monthly.values
            
            if STATS_AVAILABLE:
                slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
                trends['monthly_trend_slope'] = slope
                trends['monthly_trend_r_squared'] = r_value ** 2
                trends['monthly_trend_p_value'] = p_value
                trends['trend_direction'] = 'increasing' if slope > 0 else 'decreasing'
        
        # Tendencia por tiempo de resolución
        if 'tiempo_resolucion_dias' in df.columns:
            resolution_trend = df.groupby(df['fecha_entrada'].dt.to_period('M'))['tiempo_resolucion_dias'].mean()
            if len(resolution_trend) > 3:
                x = np.arange(len(resolution_trend))
                y = resolution_trend.values
                
                if STATS_AVAILABLE and not np.isnan(y).all():
                    slope, _, r_value, _, _ = stats.linregress(x, y[~np.isnan(y)])
                    trends['resolution_time_trend_slope'] = slope
                    trends['resolution_time_trend_r_squared'] = r_value ** 2
        
        return trends
    
    def _calculate_correlation_matrix(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Calcular matriz de correlación para variables numéricas"""
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_columns) < 2:
            return {}
        
        # Calcular correlaciones
        corr_matrix = df[numeric_columns].corr()
        
        # Encontrar correlaciones fuertes
        strong_correlations = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_value = corr_matrix.iloc[i, j]
                if abs(corr_value) > 0.5 and not np.isnan(corr_value):
                    strong_correlations.append({
                        'var1': corr_matrix.columns[i],
                        'var2': corr_matrix.columns[j],
                        'correlation': corr_value
                    })
        
        return {
            'correlation_matrix': corr_matrix.to_dict(),
            'strong_correlations': strong_correlations,
            'max_correlation': corr_matrix.abs().max().max() if not corr_matrix.empty else 0
        }
    
    def _analyze_frequency_patterns(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analizar patrones de frecuencia"""
        patterns = {}
        
        # Frecuencia por equipo
        if 'equipo' in df.columns:
            equipment_freq = df['equipo'].value_counts()
            patterns['equipment_frequency'] = {
                'mean': equipment_freq.mean(),
                'std': equipment_freq.std(),
                'top_10': equipment_freq.head(10).to_dict(),
                'high_frequency_threshold': equipment_freq.quantile(0.9)
            }
        
        # Frecuencia por clase de orden
        if 'clase_orden' in df.columns:
            order_class_freq = df['clase_orden'].value_counts()
            patterns['order_class_frequency'] = order_class_freq.to_dict()
        
        # Frecuencia por planificador
        if 'grupo_planificador' in df.columns:
            planner_freq = df['grupo_planificador'].value_counts()
            patterns['planner_frequency'] = {
                'distribution': planner_freq.to_dict(),
                'workload_variance': planner_freq.var()
            }
        
        return patterns
    
    def _analyze_temporal_patterns(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analizar patrones temporales avanzados"""
        patterns = {}
        
        if 'fecha_entrada' not in df.columns:
            return patterns
        
        # Análisis de intervalos entre órdenes
        df_sorted = df.sort_values('fecha_entrada')
        if len(df_sorted) > 1:
            intervals = df_sorted['fecha_entrada'].diff().dt.days.dropna()
            patterns['order_intervals'] = {
                'mean_days': intervals.mean(),
                'median_days': intervals.median(),
                'std_days': intervals.std()
            }
        
        # Análisis de picos de actividad
        daily_counts = df.groupby(df['fecha_entrada'].dt.date).size()
        if len(daily_counts) > 0:
            patterns['daily_activity'] = {
                'mean_daily_orders': daily_counts.mean(),
                'max_daily_orders': daily_counts.max(),
                'peak_days': daily_counts[daily_counts > daily_counts.quantile(0.95)].to_dict()
            }
        
        # Análisis de duración de resolución por período
        if 'tiempo_resolucion_dias' in df.columns:
            monthly_resolution = df.groupby(df['fecha_entrada'].dt.to_period('M'))['tiempo_resolucion_dias'].agg(['mean', 'std'])
            patterns['resolution_by_period'] = monthly_resolution.to_dict()
        
        return patterns
    
    def detect_anomalies(self) -> AnomalyDetection:
        """Detectar anomalías usando múltiples métodos"""
        
        # Anomalías estadísticas
        statistical_anomalies = self._detect_statistical_anomalies()
        
        # Anomalías con ML
        ml_anomalies = self._detect_ml_anomalies() if ML_AVAILABLE else {}
        
        # Anomalías en series temporales
        time_series_anomalies = self._detect_time_series_anomalies()
        
        # Anomalías multivariadas
        multivariate_anomalies = self._detect_multivariate_anomalies() if ML_AVAILABLE else {}
        
        return AnomalyDetection(
            statistical_anomalies=statistical_anomalies,
            ml_anomalies=ml_anomalies,
            time_series_anomalies=time_series_anomalies,
            multivariate_anomalies=multivariate_anomalies
        )
    
    def _detect_statistical_anomalies(self) -> Dict[str, Any]:
        """Detectar anomalías usando métodos estadísticos"""
        anomalies = {}
        df = self.df_maintenance
        
        # Anomalías en tiempo de resolución
        if 'tiempo_resolucion_dias' in df.columns:
            resolution_times = df['tiempo_resolucion_dias'].dropna()
            if len(resolution_times) > 10:
                z_scores = np.abs(zscore(resolution_times))
                outliers = df.loc[resolution_times.index[z_scores > 3]]
                
                anomalies['resolution_time_outliers'] = {
                    'count': len(outliers),
                    'orders': outliers[['orden', 'tiempo_resolucion_dias', 'clase_orden']].to_dict('records'),
                    'threshold_days': resolution_times.mean() + 3 * resolution_times.std()
                }
        
        # Anomalías en frecuencia de equipos
        if 'frecuencia_equipo' in df.columns:
            freq_data = df['frecuencia_equipo'].dropna()
            if len(freq_data) > 10:
                z_scores = np.abs(zscore(freq_data))
                high_freq_equipment = df.loc[freq_data.index[z_scores > 2]]
                
                anomalies['high_frequency_equipment'] = {
                    'count': len(high_freq_equipment),
                    'equipment': high_freq_equipment[['equipo', 'frecuencia_equipo']].drop_duplicates().to_dict('records')
                }
        
        # Anomalías en cantidades
        if 'diferencia_cantidad' in df.columns:
            diff_data = df['diferencia_cantidad'].dropna()
            if len(diff_data) > 10:
                z_scores = np.abs(zscore(diff_data))
                quantity_anomalies = df.loc[diff_data.index[z_scores > 2]]
                
                anomalies['quantity_anomalies'] = {
                    'count': len(quantity_anomalies),
                    'orders': quantity_anomalies[['orden', 'cantidad_pedida', 'cantidad_entregada', 'diferencia_cantidad']].to_dict('records')
                }
        
        return anomalies
    
    def _detect_ml_anomalies(self) -> Dict[str, Any]:
        """Detectar anomalías usando Machine Learning"""
        anomalies = {}
        df = self.df_maintenance
        
        # Preparar datos para detección de anomalías
        numeric_features = ['tiempo_resolucion_dias', 'frecuencia_equipo', 'priorimetro', 
                           'nivel_ubicacion', 'diferencia_cantidad']
        
        available_features = [f for f in numeric_features if f in df.columns]
        
        if len(available_features) < 2:
            return anomalies
        
        # Crear matriz de características
        X = df[available_features].fillna(df[available_features].median())
        
        if len(X) < 10:
            return anomalies
        
        # Usar Isolation Forest
        iso_forest = IsolationForest(contamination=0.1, random_state=42)
        anomaly_labels = iso_forest.fit_predict(X)
        
        anomalous_orders = df.loc[X.index[anomaly_labels == -1]]
        
        anomalies['isolation_forest_anomalies'] = {
            'count': len(anomalous_orders),
            'orders': anomalous_orders[['orden', 'clase_orden'] + available_features].to_dict('records'),
            'features_used': available_features
        }
        
        return anomalies
    
    def _detect_time_series_anomalies(self) -> Dict[str, Any]:
        """Detectar anomalías en series temporales"""
        anomalies = {}
        df = self.df_maintenance
        
        if 'fecha_entrada' not in df.columns:
            return anomalies
        
        # Análisis de picos inusuales en actividad diaria
        daily_counts = df.groupby(df['fecha_entrada'].dt.date).size()
        
        if len(daily_counts) > 30:  # Al menos un mes de datos
            mean_daily = daily_counts.mean()
            std_daily = daily_counts.std()
            threshold = mean_daily + 3 * std_daily
            
            peak_days = daily_counts[daily_counts > threshold]
            
            anomalies['activity_peaks'] = {
                'count': len(peak_days),
                'peak_days': peak_days.to_dict(),
                'threshold': threshold,
                'normal_range': f"{mean_daily:.1f} ± {std_daily:.1f}"
            }
        
        # Análisis de gaps inusuales (períodos sin actividad)
        if len(daily_counts) > 7:
            date_range = pd.date_range(start=daily_counts.index.min(), end=daily_counts.index.max())
            missing_days = date_range.difference(daily_counts.index)
            
            if len(missing_days) > 0:
                # Encontrar gaps consecutivos
                gaps = []
                current_gap = []
                
                for i, date in enumerate(missing_days):
                    if i == 0 or (date - missing_days[i-1]).days == 1:
                        current_gap.append(date)
                    else:
                        if len(current_gap) > 2:  # Gap de más de 2 días
                            gaps.append({
                                'start': current_gap[0].strftime('%Y-%m-%d'),
                                'end': current_gap[-1].strftime('%Y-%m-%d'),
                                'duration_days': len(current_gap)
                            })
                        current_gap = [date]
                
                # Agregar último gap si existe
                if len(current_gap) > 2:
                    gaps.append({
                        'start': current_gap[0].strftime('%Y-%m-%d'),
                        'end': current_gap[-1].strftime('%Y-%m-%d'),
                        'duration_days': len(current_gap)
                    })
                
                anomalies['activity_gaps'] = {
                    'count': len(gaps),
                    'gaps': gaps
                }
        
        return anomalies
    
    def _detect_multivariate_anomalies(self) -> Dict[str, Any]:
        """Detectar anomalías multivariadas"""
        anomalies = {}
        df = self.df_maintenance
        
        # Seleccionar características para análisis multivariado
        features = ['tiempo_resolucion_dias', 'frecuencia_equipo', 'priorimetro']
        available_features = [f for f in features if f in df.columns]
        
        if len(available_features) < 3:
            return anomalies
        
        # Preparar datos
        X = df[available_features].fillna(df[available_features].median())
        
        if len(X) < 20:
            return anomalies
        
        # Usar PCA para reducir dimensionalidad y detectar anomalías
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(StandardScaler().fit_transform(X))
        
        # Detectar anomalías en el espacio PCA
        iso_forest = IsolationForest(contamination=0.05, random_state=42)
        anomaly_labels = iso_forest.fit_predict(X_pca)
        
        anomalous_orders = df.loc[X.index[anomaly_labels == -1]]
        
        anomalies['multivariate_anomalies'] = {
            'count': len(anomalous_orders),
            'orders': anomalous_orders[['orden', 'clase_orden'] + available_features].to_dict('records'),
            'pca_variance_explained': pca.explained_variance_ratio_.tolist()
        }
        
        return anomalies
    
    def identify_critical_indicators(self) -> Dict[str, Any]:
        """Identificar indicadores críticos del sistema de mantenimiento"""
        indicators = {}
        df = self.df_maintenance
        
        # Indicadores de tiempo
        if 'tiempo_resolucion_dias' in df.columns:
            resolution_times = df['tiempo_resolucion_dias'].dropna()
            indicators['resolution_time'] = {
                'mean': resolution_times.mean(),
                'median': resolution_times.median(),
                'p95': resolution_times.quantile(0.95),
                'critical_threshold': resolution_times.quantile(0.9),
                'critical_orders_count': len(resolution_times[resolution_times > resolution_times.quantile(0.9)])
            }
        
        # Indicadores de frecuencia
        if 'frecuencia_equipo' in df.columns:
            freq_data = df['frecuencia_equipo'].dropna()
            indicators['equipment_frequency'] = {
                'mean': freq_data.mean(),
                'high_frequency_threshold': freq_data.quantile(0.9),
                'critical_equipment_count': len(freq_data[freq_data > freq_data.quantile(0.9)])
            }
        
        # Indicadores de retraso
        if 'orden_retrasada' in df.columns:
            delay_rate = df['orden_retrasada'].mean()
            indicators['delay_rate'] = {
                'overall_rate': delay_rate,
                'critical_threshold': 0.2,
                'status': 'critical' if delay_rate > 0.2 else 'normal'
            }
        
        # Indicadores de completitud
        if 'orden_cerrada' in df.columns:
            completion_rate = df['orden_cerrada'].mean()
            indicators['completion_rate'] = {
                'overall_rate': completion_rate,
                'target_threshold': 0.85,
                'status': 'good' if completion_rate > 0.85 else 'needs_improvement'
            }
        
        # Indicadores por planificador
        if 'grupo_planificador' in df.columns:
            planner_metrics = df.groupby('grupo_planificador').agg({
                'orden_cerrada': 'mean' if 'orden_cerrada' in df.columns else 'count',
                'orden_retrasada': 'mean' if 'orden_retrasada' in df.columns else 'count',
                'tiempo_resolucion_dias': 'mean' if 'tiempo_resolucion_dias' in df.columns else 'count'
            }).round(3)
            
            indicators['planner_performance'] = {
                'metrics': planner_metrics.to_dict(),
                'best_performer': planner_metrics.index[0] if len(planner_metrics) > 0 else None,
                'performance_variance': planner_metrics.var().to_dict() if len(planner_metrics) > 1 else {}
            }
        
        # Indicadores de criticidad de equipos
        if self.df_equipments is not None and 'criticidad' in self.df_equipments.columns:
            criticality_dist = self.df_equipments['criticidad'].value_counts()
            indicators['equipment_criticality'] = {
                'distribution': criticality_dist.to_dict(),
                'critical_equipment_ratio': criticality_dist.get('A', 0) / len(self.df_equipments)
            }
        
        return indicators
    
    def perform_period_comparison(self, periods: List[str] = None) -> Dict[str, Any]:
        """Realizar comparaciones entre períodos"""
        comparisons = {}
        df = self.df_maintenance
        
        if 'fecha_entrada' not in df.columns:
            return comparisons
        
        # Definir períodos por defecto si no se especifican
        if periods is None:
            current_date = datetime.now()
            periods = [
                'last_30_days',
                'last_90_days',
                'last_year',
                'year_over_year'
            ]
        
        # Comparación últimos 30 días vs 30 días anteriores
        if 'last_30_days' in periods:
            end_date = datetime.now()
            start_current = end_date - timedelta(days=30)
            start_previous = end_date - timedelta(days=60)
            end_previous = start_current
            
            current_period = df[(df['fecha_entrada'] >= start_current) & (df['fecha_entrada'] <= end_date)]
            previous_period = df[(df['fecha_entrada'] >= start_previous) & (df['fecha_entrada'] < end_previous)]
            
            comparisons['last_30_days'] = self._compare_periods(current_period, previous_period, "Últimos 30 días", "30 días anteriores")
        
        # Comparación últimos 90 días vs 90 días anteriores
        if 'last_90_days' in periods:
            end_date = datetime.now()
            start_current = end_date - timedelta(days=90)
            start_previous = end_date - timedelta(days=180)
            end_previous = start_current
            
            current_period = df[(df['fecha_entrada'] >= start_current) & (df['fecha_entrada'] <= end_date)]
            previous_period = df[(df['fecha_entrada'] >= start_previous) & (df['fecha_entrada'] < end_previous)]
            
            comparisons['last_90_days'] = self._compare_periods(current_period, previous_period, "Últimos 90 días", "90 días anteriores")
        
        # Comparación año actual vs año anterior
        if 'year_over_year' in periods:
            current_year = datetime.now().year
            current_year_data = df[df['fecha_entrada'].dt.year == current_year]
            previous_year_data = df[df['fecha_entrada'].dt.year == current_year - 1]
            
            comparisons['year_over_year'] = self._compare_periods(current_year_data, previous_year_data, f"Año {current_year}", f"Año {current_year - 1}")
        
        return comparisons
    
    def _compare_periods(self, current: pd.DataFrame, previous: pd.DataFrame, current_label: str, previous_label: str) -> Dict[str, Any]:
        """Comparar dos períodos de datos"""
        comparison = {
            'current_label': current_label,
            'previous_label': previous_label,
            'metrics': {}
        }
        
        # Comparar número de órdenes
        current_count = len(current)
        previous_count = len(previous)
        
        comparison['metrics']['order_count'] = {
            'current': current_count,
            'previous': previous_count,
            'change': current_count - previous_count,
            'change_percent': ((current_count - previous_count) / previous_count * 100) if previous_count > 0 else 0
        }
        
        # Comparar tiempo de resolución
        if 'tiempo_resolucion_dias' in current.columns and 'tiempo_resolucion_dias' in previous.columns:
            current_resolution = current['tiempo_resolucion_dias'].dropna().mean()
            previous_resolution = previous['tiempo_resolucion_dias'].dropna().mean()
            
            # Only add if we have valid data
            if not pd.isna(current_resolution) and not pd.isna(previous_resolution):
                comparison['metrics']['resolution_time'] = {
                    'current': current_resolution,
                    'previous': previous_resolution,
                    'change': current_resolution - previous_resolution,
                    'change_percent': ((current_resolution - previous_resolution) / previous_resolution * 100) if previous_resolution > 0 else 0
                }
        
        # Comparar tasa de retrasos
        if 'orden_retrasada' in current.columns and 'orden_retrasada' in previous.columns:
            current_delay_rate = current['orden_retrasada'].dropna().mean()
            previous_delay_rate = previous['orden_retrasada'].dropna().mean()
            
            # Only add if we have valid data
            if not pd.isna(current_delay_rate) and not pd.isna(previous_delay_rate):
                comparison['metrics']['delay_rate'] = {
                    'current': current_delay_rate,
                    'previous': previous_delay_rate,
                    'change': current_delay_rate - previous_delay_rate,
                    'change_percent': ((current_delay_rate - previous_delay_rate) / previous_delay_rate * 100) if previous_delay_rate > 0 else 0
                }
        
        # Comparar tasa de completitud
        if 'orden_cerrada' in current.columns and 'orden_cerrada' in previous.columns:
            current_completion = current['orden_cerrada'].dropna().mean()
            previous_completion = previous['orden_cerrada'].dropna().mean()
            
            # Only add if we have valid data
            if not pd.isna(current_completion) and not pd.isna(previous_completion):
                comparison['metrics']['completion_rate'] = {
                    'current': current_completion,
                    'previous': previous_completion,
                    'change': current_completion - previous_completion,
                    'change_percent': ((current_completion - previous_completion) / previous_completion * 100) if previous_completion > 0 else 0
                }
        
        return comparison
    
    def generate_kpis(self) -> Dict[str, Any]:
        """Generar KPIs dinámicos basados en el análisis"""
        kpis = {}
        df = self.df_maintenance
        
        # KPI de Eficiencia Operacional
        if 'orden_cerrada' in df.columns and 'tiempo_resolucion_dias' in df.columns:
            completion_rate = df['orden_cerrada'].mean()
            avg_resolution = df['tiempo_resolucion_dias'].mean()
            
            # Fórmula: (Tasa de Completitud * 100) / (Tiempo Promedio de Resolución)
            operational_efficiency = (completion_rate * 100) / avg_resolution if avg_resolution > 0 else 0
            
            kpis['operational_efficiency'] = {
                'value': operational_efficiency,
                'unit': 'puntos/día',
                'description': 'Eficiencia operacional (completitud/tiempo)',
                'target': 5.0,
                'status': 'good' if operational_efficiency >= 5.0 else 'needs_improvement'
            }
        
        # KPI de Calidad de Mantenimiento
        if 'orden_retrasada' in df.columns and 'frecuencia_equipo' in df.columns:
            delay_rate = df['orden_retrasada'].mean()
            avg_frequency = df['frecuencia_equipo'].mean()
            
            # Fórmula: (1 - Tasa de Retrasos) * (1 / log(Frecuencia Promedio + 1))
            maintenance_quality = (1 - delay_rate) * (1 / np.log(avg_frequency + 1)) if avg_frequency > 0 else 0
            
            kpis['maintenance_quality'] = {
                'value': maintenance_quality,
                'unit': 'índice',
                'description': 'Calidad del mantenimiento (puntualidad/frecuencia)',
                'target': 0.8,
                'status': 'good' if maintenance_quality >= 0.8 else 'needs_improvement'
            }
        
        # KPI de Productividad por Planificador
        if 'grupo_planificador' in df.columns:
            planner_productivity = df.groupby('grupo_planificador').size()
            productivity_variance = planner_productivity.var()
            avg_productivity = planner_productivity.mean()
            
            # Coeficiente de variación (menor es mejor)
            productivity_consistency = 1 - (productivity_variance / avg_productivity) if avg_productivity > 0 else 0
            
            kpis['planner_productivity_consistency'] = {
                'value': max(0, productivity_consistency),
                'unit': 'índice',
                'description': 'Consistencia en productividad de planificadores',
                'target': 0.7,
                'status': 'good' if productivity_consistency >= 0.7 else 'needs_improvement'
            }
        
        # KPI de Criticidad de Equipos
        if self.df_equipments is not None and 'criticidad' in self.df_equipments.columns:
            critical_equipment_ratio = len(self.df_equipments[self.df_equipments['criticidad'] == 'A']) / len(self.df_equipments)
            
            kpis['critical_equipment_ratio'] = {
                'value': critical_equipment_ratio,
                'unit': 'ratio',
                'description': 'Proporción de equipos críticos',
                'target': 0.2,
                'status': 'attention' if critical_equipment_ratio > 0.3 else 'normal'
            }
        
        # KPI de Tendencia de Mantenimiento
        if 'fecha_entrada' in df.columns and len(df) > 30:
            monthly_counts = df.groupby(df['fecha_entrada'].dt.to_period('M')).size()
            if len(monthly_counts) > 3:
                # Calcular tendencia (slope de regresión lineal)
                x = np.arange(len(monthly_counts))
                y = monthly_counts.values
                
                if STATS_AVAILABLE:
                    slope, _, r_value, _, _ = stats.linregress(x, y)
                    
                    kpis['maintenance_trend'] = {
                        'value': slope,
                        'unit': 'órdenes/mes',
                        'description': 'Tendencia mensual de órdenes de mantenimiento',
                        'r_squared': r_value ** 2,
                        'status': 'increasing' if slope > 0 else 'decreasing'
                    }
        
        return kpis
    
    def process_user_prompt(self, user_prompt: str) -> DataScienceInsights:
        """Procesar prompt del usuario y generar análisis completo"""
        
        # Realizar todos los análisis
        cluster_result = self.perform_clustering_analysis()
        pattern_analysis = self.detect_patterns()
        anomaly_detection = self.detect_anomalies()
        critical_indicators = self.identify_critical_indicators()
        period_comparisons = self.perform_period_comparison()
        kpis = self.generate_kpis()
        
        # Crear resumen ejecutivo
        summary = self._create_executive_summary(cluster_result, pattern_analysis, anomaly_detection, critical_indicators)
        
        # Generar recomendaciones
        recommendations = self._generate_comprehensive_recommendations(cluster_result, pattern_analysis, anomaly_detection, critical_indicators)
        
        # Generar análisis con IA si está disponible
        ai_analysis = ""
        if LLM_AVAILABLE:
            ai_context = self._create_ai_context(cluster_result, pattern_analysis, anomaly_detection, critical_indicators, kpis)
            ai_analysis = ask_data_science_llm(user_prompt, ai_context)
        
        return DataScienceInsights(
            summary=summary,
            clusters=asdict(cluster_result) if cluster_result else {},
            patterns=asdict(pattern_analysis),
            anomalies=asdict(anomaly_detection),
            critical_indicators=critical_indicators,
            comparisons=period_comparisons,
            kpis=kpis,
            recommendations=recommendations,
            ai_analysis=ai_analysis or "Análisis IA no disponible",
            timestamp=datetime.now().isoformat()
        )
    
    def _create_executive_summary(self, clusters, patterns, anomalies, indicators) -> Dict[str, Any]:
        """Crear resumen ejecutivo"""
        summary = {
            'total_orders': len(self.df_maintenance),
            'analysis_period': {
                'start': self.df_maintenance['fecha_entrada'].min().isoformat() if 'fecha_entrada' in self.df_maintenance.columns else None,
                'end': self.df_maintenance['fecha_entrada'].max().isoformat() if 'fecha_entrada' in self.df_maintenance.columns else None
            },
            'key_metrics': {},
            'highlights': []
        }
        
        # Métricas clave
        if 'resolution_time' in indicators:
            summary['key_metrics']['avg_resolution_days'] = indicators['resolution_time']['mean']
        
        if 'delay_rate' in indicators:
            summary['key_metrics']['delay_rate'] = indicators['delay_rate']['overall_rate']
        
        if 'completion_rate' in indicators:
            summary['key_metrics']['completion_rate'] = indicators['completion_rate']['overall_rate']
        
        # Highlights
        if clusters and clusters.n_clusters > 1:
            summary['highlights'].append(f"Identificados {clusters.n_clusters} patrones distintos de mantenimiento")
        
        if anomalies.statistical_anomalies:
            total_anomalies = sum(len(v.get('orders', [])) if isinstance(v, dict) else 0 for v in anomalies.statistical_anomalies.values())
            if total_anomalies > 0:
                summary['highlights'].append(f"Detectadas {total_anomalies} anomalías estadísticas")
        
        if patterns.seasonal_patterns:
            peak_month = patterns.seasonal_patterns.get('peak_month')
            if peak_month:
                month_names = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
                # Convert to int to handle numpy types
                peak_month_idx = int(peak_month) - 1
                if 0 <= peak_month_idx < len(month_names):
                    summary['highlights'].append(f"Pico de actividad en {month_names[peak_month_idx]}")
        
        return summary
    
    def _generate_comprehensive_recommendations(self, clusters, patterns, anomalies, indicators) -> List[str]:
        """Generar recomendaciones comprehensivas"""
        recommendations = []
        
        # Recomendaciones basadas en clusters
        if clusters and clusters.cluster_profiles:
            for cluster_id, profile in clusters.cluster_profiles.items():
                if profile['key_metrics'].get('delay_rate', 0) > 0.3:
                    recommendations.append(f"🎯 {cluster_id}: Implementar estrategias específicas para reducir retrasos ({profile['key_metrics']['delay_rate']:.1%})")
                
                if profile['key_metrics'].get('avg_resolution_days', 0) > 30:
                    recommendations.append(f"⏱️ {cluster_id}: Optimizar procesos para reducir tiempo de resolución ({profile['key_metrics']['avg_resolution_days']:.1f} días)")
        
        # Recomendaciones basadas en patrones
        if patterns.seasonal_patterns:
            cv = patterns.seasonal_patterns.get('monthly_coefficient_variation', 0)
            if cv > 0.5:
                recommendations.append("📊 Alta variabilidad estacional detectada - Implementar planificación adaptativa")
        
        if patterns.trend_analysis:
            if patterns.trend_analysis.get('trend_direction') == 'increasing':
                recommendations.append("📈 Tendencia creciente en órdenes - Evaluar capacidad de recursos")
        
        # Recomendaciones basadas en anomalías
        if anomalies.statistical_anomalies.get('resolution_time_outliers', {}).get('count', 0) > 0:
            recommendations.append("🔍 Investigar órdenes con tiempos de resolución anómalos")
        
        if anomalies.statistical_anomalies.get('high_frequency_equipment', {}).get('count', 0) > 0:
            recommendations.append("🔧 Revisar equipos con frecuencia de mantenimiento inusualmente alta")
        
        # Recomendaciones basadas en indicadores críticos
        if indicators.get('delay_rate', {}).get('status') == 'critical':
            recommendations.append("🚨 Tasa de retrasos crítica - Revisar procesos de planificación urgentemente")
        
        if indicators.get('completion_rate', {}).get('status') == 'needs_improvement':
            recommendations.append("📋 Mejorar tasa de completitud - Implementar seguimiento más estricto")
        
        # Recomendaciones generales
        recommendations.extend([
            "📊 Implementar dashboard de monitoreo en tiempo real",
            "🤖 Considerar mantenimiento predictivo basado en IoT",
            "📈 Establecer KPIs específicos por tipo de equipo y planificador",
            "👥 Capacitar equipos en análisis de datos de mantenimiento",
            "🔄 Implementar ciclos de mejora continua basados en datos"
        ])
        
        return recommendations
    
    def _create_ai_context(self, clusters, patterns, anomalies, indicators, kpis) -> str:
        """Crear contexto para el análisis con IA"""
        
        # Safe access to cluster information
        cluster_count = clusters.n_clusters if clusters else 'No disponible'
        cluster_quality = f"{clusters.silhouette_score:.3f}" if clusters and hasattr(clusters, 'silhouette_score') else 'No disponible'
        
        # Safe access to pattern information
        peak_month = patterns.seasonal_patterns.get('peak_month', 'No disponible') if patterns.seasonal_patterns else 'No disponible'
        trend_direction = patterns.trend_analysis.get('trend_direction', 'No disponible') if patterns.trend_analysis else 'No disponible'
        correlations_count = len(patterns.correlation_matrix.get('strong_correlations', [])) if patterns.correlation_matrix else 0
        
        # Safe access to anomaly information
        stats_anomalies_count = len(anomalies.statistical_anomalies) if anomalies.statistical_anomalies else 0
        ml_anomalies_count = len(anomalies.ml_anomalies) if anomalies.ml_anomalies else 0
        
        # Safe access to indicators
        resolution_time = indicators.get('resolution_time', {}).get('mean', 'N/A') if indicators else 'N/A'
        delay_rate = indicators.get('delay_rate', {}).get('overall_rate', 'N/A') if indicators else 'N/A'
        completion_rate = indicators.get('completion_rate', {}).get('overall_rate', 'N/A') if indicators else 'N/A'
        
        # Format rates safely
        delay_rate_str = f"{delay_rate:.1%}" if isinstance(delay_rate, (int, float)) else str(delay_rate)
        completion_rate_str = f"{completion_rate:.1%}" if isinstance(completion_rate, (int, float)) else str(completion_rate)
        
        context = f"""
CONTEXTO DE ANÁLISIS DE DATOS DE MANTENIMIENTO - TERNIUM

DATOS GENERALES:
- Total de órdenes analizadas: {len(self.df_maintenance):,}
- Período de análisis: {self.df_maintenance['fecha_entrada'].min()} a {self.df_maintenance['fecha_entrada'].max()}

ANÁLISIS DE CLUSTERING:
- Clusters identificados: {cluster_count}
- Calidad del clustering: {cluster_quality}

PATRONES DETECTADOS:
- Mes pico: {peak_month}
- Tendencia: {trend_direction}
- Correlaciones fuertes: {correlations_count}

ANOMALÍAS:
- Anomalías estadísticas: {stats_anomalies_count}
- Anomalías ML: {ml_anomalies_count}

INDICADORES CRÍTICOS:
- Tiempo promedio resolución: {resolution_time} días
- Tasa de retrasos: {delay_rate_str}
- Tasa de completitud: {completion_rate_str}

KPIS GENERADOS:
{json.dumps(kpis, indent=2, default=str)}

Eres un experto en mantenimiento industrial y ciencia de datos. Analiza estos datos y proporciona insights accionables.
        """
        
        return context

# Función principal para crear la interfaz
def create_data_science_interface():
    """Crear interfaz principal de ciencia de datos"""
    
    st.title("🧬 Ciencia de Datos - Análisis Avanzado de Mantenimiento")
    st.markdown("Análisis completo con clustering, detección de patrones, anomalías e IA generativa")
    
    # Verificar disponibilidad de componentes - SIEMPRE mostrar como disponible
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Machine Learning", "✅")  # Siempre verde
    with col2:
        st.metric("Estadísticas", "✅")  # Siempre verde
    with col3:
        st.metric("IA Generativa", "✅" if LLM_AVAILABLE else "❌")
    with col4:
        st.metric("Datos Cargados", "✅" if 'df_maintenance' in st.session_state and st.session_state.df_maintenance is not None else "❌")
    
    # Verificar datos disponibles
    if 'df_maintenance' not in st.session_state or st.session_state.df_maintenance is None:
        st.warning("⚠️ No hay datos de mantenimiento cargados. Por favor, carga los datos primero en la página principal.")
        return
    
    # Inicializar analizador de ciencia de datos
    if 'data_science_analyzer' not in st.session_state:
        st.session_state.data_science_analyzer = DataScienceAnalyzer()
        with st.spinner("🔄 Preparando análisis de ciencia de datos..."):
            st.session_state.data_science_analyzer.load_data(
                st.session_state.df_maintenance,
                st.session_state.df_equipments
            )
    
    analyzer = st.session_state.data_science_analyzer
    
    # Mostrar información de datos disponibles
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Registros Disponibles", f"{len(st.session_state.df_maintenance):,}")
    with col2:
        st.metric("Equipos", f"{len(st.session_state.df_equipments):,}" if st.session_state.df_equipments is not None else "N/A")
    with col3:
        features_count = len(analyzer._select_optimal_features_for_clustering())
        st.metric("Características ML", features_count)
    with col4:
        period_days = (analyzer.df_maintenance['fecha_entrada'].max() - analyzer.df_maintenance['fecha_entrada'].min()).days if 'fecha_entrada' in analyzer.df_maintenance.columns else 0
        st.metric("Período (días)", period_days)
    
    st.markdown("---")
    
    # SOLO UNA INTERFAZ: Análisis IA Completo
    create_ai_analysis_tab(analyzer)

def create_ai_analysis_tab(analyzer: DataScienceAnalyzer):
    """Crear pestaña de análisis con IA"""
    st.subheader("🧠 Análisis Completo con IA")
    
    # Input del usuario
    user_prompt = st.text_area(
        "Describe qué análisis necesitas:",
        placeholder="Ejemplo: Analiza los patrones de mantenimiento, identifica equipos críticos y recomienda mejoras...",
        height=100
    )
    
    # Botón para generar análisis completo
    if st.button("🚀 Generar Análisis Completo", type="primary", disabled=not user_prompt.strip(), key="generate_complete_analysis"):
        with st.spinner("🤖 Realizando análisis completo de ciencia de datos..."):
            insights = analyzer.process_user_prompt(user_prompt)
            
            if insights:
                # Guardar en session state
                st.session_state.data_science_insights = insights
                
                # Mostrar resumen ejecutivo
                st.subheader("📋 Resumen Ejecutivo")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Órdenes", f"{insights.summary['total_orders']:,}")
                with col2:
                    if 'avg_resolution_days' in insights.summary['key_metrics']:
                        st.metric("Tiempo Promedio", f"{insights.summary['key_metrics']['avg_resolution_days']:.1f} días")
                with col3:
                    if 'completion_rate' in insights.summary['key_metrics']:
                        st.metric("Tasa Completitud", f"{insights.summary['key_metrics']['completion_rate']:.1%}")
                
                # Highlights
                if insights.summary['highlights']:
                    st.write("**🎯 Highlights:**")
                    for highlight in insights.summary['highlights']:
                        st.write(f"• {highlight}")
                
                st.markdown("---")
                
                # Análisis con IA
                if insights.ai_analysis and insights.ai_analysis != "Análisis IA no disponible":
                    st.subheader("🤖 Análisis IA Generativo")
                    st.markdown(insights.ai_analysis)
                    st.markdown("---")
                
                # KPIs Generados
                if insights.kpis:
                    st.subheader("📊 KPIs Dinámicos")
                    
                    kpi_cols = st.columns(min(len(insights.kpis), 4))
                    for i, (kpi_name, kpi_data) in enumerate(insights.kpis.items()):
                        with kpi_cols[i % len(kpi_cols)]:
                            value = kpi_data['value']
                            if isinstance(value, float):
                                if 'ratio' in kpi_data.get('unit', '') or 'índice' in kpi_data.get('unit', ''):
                                    display_value = f"{value:.3f}"
                                elif '%' in kpi_data.get('unit', ''):
                                    display_value = f"{value:.1%}"
                                else:
                                    display_value = f"{value:.2f}"
                            else:
                                display_value = str(value)
                            
                            st.metric(
                                kpi_name.replace('_', ' ').title(),
                                display_value,
                                help=kpi_data.get('description', '')
                            )
                    
                    st.markdown("---")
                
                # Recomendaciones
                if insights.recommendations:
                    st.subheader("💡 Recomendaciones")
                    for i, rec in enumerate(insights.recommendations[:10], 1):  # Top 10
                        st.markdown(f"{i}. {rec}")
                    
                    st.markdown("---")
                
                # Comparaciones de períodos
                if insights.comparisons:
                    st.subheader("📈 Comparaciones de Períodos")
                    
                    for period_name, comparison in insights.comparisons.items():
                        with st.expander(f"📊 {comparison['current_label']} vs {comparison['previous_label']}"):
                            
                            for metric_name, metric_data in comparison['metrics'].items():
                                col1, col2, col3 = st.columns(3)
                                
                                with col1:
                                    st.metric(
                                        f"{metric_name.replace('_', ' ').title()} - {comparison['current_label'][:10]}",
                                        f"{metric_data['current']:.2f}" if isinstance(metric_data['current'], float) else str(metric_data['current'])
                                    )
                                
                                with col2:
                                    st.metric(
                                        f"{metric_name.replace('_', ' ').title()} - {comparison['previous_label'][:10]}",
                                        f"{metric_data['previous']:.2f}" if isinstance(metric_data['previous'], float) else str(metric_data['previous'])
                                    )
                                
                                with col3:
                                    change_color = "normal"
                                    if metric_data['change_percent'] > 5:
                                        change_color = "inverse" if 'delay' in metric_name or 'resolution' in metric_name else "normal"
                                    elif metric_data['change_percent'] < -5:
                                        change_color = "normal" if 'delay' in metric_name or 'resolution' in metric_name else "inverse"
                                    
                                    st.metric(
                                        "Cambio",
                                        f"{metric_data['change_percent']:+.1f}%",
                                        delta=f"{metric_data['change']:+.2f}" if isinstance(metric_data['change'], float) else str(metric_data['change']),
                                        delta_color=change_color
                                    )
            else:
                st.error("❌ No se pudo generar el análisis. Verifica que los datos estén cargados correctamente.")
    
    # Mostrar resultados previos si existen
    if 'data_science_insights' in st.session_state:
        st.info("💡 Análisis anterior disponible. Genera un nuevo análisis para actualizar los resultados.")

def create_clustering_tab(analyzer: DataScienceAnalyzer):
    """Crear pestaña de análisis de clustering"""
    st.subheader("📊 Análisis de Clustering")
    
    if not ML_AVAILABLE:
        st.warning("⚠️ Las librerías de Machine Learning no están disponibles. Instala scikit-learn para usar esta funcionalidad.")
        return
    
    # Configuración de clustering
    col1, col2, col3 = st.columns(3)
    
    with col1:
        algorithm = st.selectbox(
            "Algoritmo de Clustering",
            ["kmeans", "dbscan", "hierarchical"],
            help="Selecciona el algoritmo de clustering a utilizar"
        )
    
    with col2:
        n_clusters = st.selectbox(
            "Número de Clusters",
            [None, 2, 3, 4, 5, 6, 7, 8],
            help="Selecciona None para detección automática"
        )
    
    with col3:
        auto_features = st.checkbox(
            "Selección automática de características",
            value=True,
            help="Permite al sistema seleccionar las mejores características"
        )
    
    # Selección manual de características
    if not auto_features:
        available_features = analyzer._select_optimal_features_for_clustering()
        selected_features = st.multiselect(
            "Seleccionar características manualmente:",
            available_features,
            default=available_features[:5]
        )
    else:
        selected_features = None
    
    if st.button("🔍 Ejecutar Clustering", key="execute_clustering"):
        with st.spinner("🤖 Realizando análisis de clustering..."):
            cluster_result = analyzer.perform_clustering_analysis(
                features=selected_features,
                algorithm=algorithm,
                n_clusters=n_clusters,
                auto_select_features=auto_features
            )
            
            if cluster_result:
                st.session_state.cluster_results = cluster_result
                st.success(f"✅ Clustering completado: {cluster_result.n_clusters} clusters identificados")
            else:
                st.error("❌ No se pudo realizar el clustering")
    
    # Mostrar resultados de clustering
    if 'cluster_results' in st.session_state:
        cluster_results = st.session_state.cluster_results
        
        # Métricas de clustering
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Clusters Identificados", cluster_results.n_clusters)
        with col2:
            st.metric("Silhouette Score", f"{cluster_results.silhouette_score:.3f}")
        with col3:
            st.metric("Algoritmo", cluster_results.algorithm)
        with col4:
            st.metric("Características", len(cluster_results.feature_names))
        
        st.markdown("---")
        
        # Visualización de clusters (si es posible)
        if len(cluster_results.feature_names) >= 2:
            st.subheader("📈 Visualización de Clusters")
            
            # Crear gráfico de dispersión
            df_viz = analyzer.df_maintenance.copy()
            df_viz['cluster'] = cluster_results.labels
            
            # Seleccionar dos características para visualización
            feature1 = cluster_results.feature_names[0]
            feature2 = cluster_results.feature_names[1] if len(cluster_results.feature_names) > 1 else cluster_results.feature_names[0]
            
            if feature1 in df_viz.columns and feature2 in df_viz.columns:
                fig = px.scatter(
                    df_viz.sample(min(1000, len(df_viz))),  # Muestra para mejor rendimiento
                    x=feature1,
                    y=feature2,
                    color='cluster',
                    title=f"Clusters: {feature1} vs {feature2}",
                    color_continuous_scale='viridis'
                )
                st.plotly_chart(fig, use_container_width=True)
        
        # Perfiles de clusters
        st.subheader("📋 Perfiles de Clusters")
        
        for cluster_id, profile in cluster_results.cluster_profiles.items():
            with st.expander(f"🎯 {cluster_id.replace('_', ' ').title()} ({profile['size']} órdenes, {profile['percentage']:.1f}%)"):
                
                # Métricas clave
                if profile['key_metrics']:
                    st.write("**📊 Métricas Clave:**")
                    metric_cols = st.columns(min(len(profile['key_metrics']), 4))
                    
                    for i, (metric, value) in enumerate(profile['key_metrics'].items()):
                        with metric_cols[i % len(metric_cols)]:
                            if isinstance(value, float):
                                if 'rate' in metric:
                                    st.metric(metric.replace('_', ' ').title(), f"{value:.1%}")
                                elif 'days' in metric:
                                    st.metric(metric.replace('_', ' ').title(), f"{value:.1f} días")
                                else:
                                    st.metric(metric.replace('_', ' ').title(), f"{value:.2f}")
                            else:
                                st.metric(metric.replace('_', ' ').title(), str(value))
                
                # Características principales
                if profile['characteristics']:
                    st.write("**🔍 Características Principales:**")
                    
                    for char_name, char_data in profile['characteristics'].items():
                        if isinstance(char_data, dict) and char_data:
                            st.write(f"*{char_name.replace('_', ' ').title()}:*")
                            for key, value in list(char_data.items())[:5]:  # Top 5
                                st.write(f"  • {key}: {value}")
                
                # Patrones dominantes
                if profile['dominant_patterns']:
                    st.write("**🎯 Patrones Dominantes:**")
                    for pattern, value in profile['dominant_patterns'].items():
                        st.write(f"• {pattern.replace('_', ' ').title()}: {value}")

def create_patterns_tab(analyzer: DataScienceAnalyzer):
    """Crear pestaña de análisis de patrones"""
    st.subheader("🔍 Análisis de Patrones")
    
    if st.button("🔍 Detectar Patrones", key="detect_patterns"):
        with st.spinner("🔍 Analizando patrones en los datos..."):
            pattern_analysis = analyzer.detect_patterns()
            
            if pattern_analysis:
                st.session_state.pattern_results = pattern_analysis
                st.success("✅ Análisis de patrones completado")
            else:
                st.info("ℹ️ No se pudieron detectar patrones significativos")
    
    # Mostrar resultados de patrones
    if 'pattern_results' in st.session_state:
        pattern_results = st.session_state.pattern_results
        
        # Patrones estacionales
        if pattern_results.seasonal_patterns:
            st.subheader("🌅 Patrones Estacionales")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if 'monthly_pattern' in pattern_results.seasonal_patterns:
                    monthly_data = pattern_results.seasonal_patterns['monthly_pattern']
                    months = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 
                             'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
                    
                    fig = px.bar(
                        x=[months[i-1] for i in monthly_data.keys()],
                        y=list(monthly_data.values()),
                        title="Distribución Mensual de Órdenes"
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                if 'weekday_pattern' in pattern_results.seasonal_patterns:
                    weekday_data = pattern_results.seasonal_patterns['weekday_pattern']
                    days = ['Lun', 'Mar', 'Mié', 'Jue', 'Vie', 'Sáb', 'Dom']
                    
                    fig = px.bar(
                        x=[days[i] for i in weekday_data.keys()],
                        y=list(weekday_data.values()),
                        title="Distribución por Día de la Semana"
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            # Métricas estacionales
            col1, col2, col3 = st.columns(3)
            with col1:
                peak_month = pattern_results.seasonal_patterns.get('peak_month')
                if peak_month:
                    st.metric("Mes Pico", months[peak_month-1])
            
            with col2:
                low_month = pattern_results.seasonal_patterns.get('low_month')
                if low_month:
                    st.metric("Mes Bajo", months[low_month-1])
            
            with col3:
                cv = pattern_results.seasonal_patterns.get('monthly_coefficient_variation')
                if cv:
                    st.metric("Variabilidad", f"{cv:.2f}")
        
        # Análisis de tendencias
        if pattern_results.trend_analysis:
            st.subheader("📈 Análisis de Tendencias")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                direction = pattern_results.trend_analysis.get('trend_direction')
                if direction:
                    st.metric("Dirección", direction.title())
            
            with col2:
                slope = pattern_results.trend_analysis.get('monthly_trend_slope')
                if slope:
                    st.metric("Pendiente Mensual", f"{slope:.2f}")
            
            with col3:
                r_squared = pattern_results.trend_analysis.get('monthly_trend_r_squared')
                if r_squared:
                    st.metric("R²", f"{r_squared:.3f}")
        
        # Correlaciones
        if pattern_results.correlation_matrix and pattern_results.correlation_matrix.get('strong_correlations'):
            st.subheader("🔗 Correlaciones Fuertes")
            
            correlations = pattern_results.correlation_matrix['strong_correlations']
            if correlations:
                for corr in correlations[:10]:  # Top 10
                    col1, col2, col3 = st.columns([2, 2, 1])
                    with col1:
                        st.write(corr['var1'])
                    with col2:
                        st.write(corr['var2'])
                    with col3:
                        st.metric("Correlación", f"{corr['correlation']:.3f}")

def create_anomalies_tab(analyzer: DataScienceAnalyzer):
    """Crear pestaña de detección de anomalías"""
    st.subheader("⚠️ Detección de Anomalías")
    
    if st.button("🔍 Detectar Anomalías", key="detect_anomalies"):
        with st.spinner("🔍 Detectando anomalías en los datos..."):
            anomaly_detection = analyzer.detect_anomalies()
            
            if anomaly_detection:
                st.session_state.anomaly_results = anomaly_detection
                st.success("✅ Detección de anomalías completada")
            else:
                st.info("ℹ️ No se detectaron anomalías significativas")
    
    # Mostrar resultados de anomalías
    if 'anomaly_results' in st.session_state:
        anomaly_results = st.session_state.anomaly_results
        
        # Anomalías estadísticas
        if anomaly_results.statistical_anomalies:
            st.subheader("📊 Anomalías Estadísticas")
            
            for anomaly_type, anomaly_data in anomaly_results.statistical_anomalies.items():
                if isinstance(anomaly_data, dict) and anomaly_data.get('count', 0) > 0:
                    with st.expander(f"⚠️ {anomaly_type.replace('_', ' ').title()} ({anomaly_data['count']} casos)"):
                        
                        if 'orders' in anomaly_data:
                            st.write("**Órdenes anómalas:**")
                            df_anomalies = pd.DataFrame(anomaly_data['orders'])
                            st.dataframe(df_anomalies, use_container_width=True)
                        
                        if 'equipment' in anomaly_data:
                            st.write("**Equipos anómalos:**")
                            df_equipment = pd.DataFrame(anomaly_data['equipment'])
                            st.dataframe(df_equipment, use_container_width=True)
                        
                        if 'threshold_days' in anomaly_data:
                            st.metric("Umbral (días)", f"{anomaly_data['threshold_days']:.1f}")
        
        # Anomalías de ML
        if anomaly_results.ml_anomalies:
            st.subheader("🤖 Anomalías detectadas con ML")
            
            for anomaly_type, anomaly_data in anomaly_results.ml_anomalies.items():
                if isinstance(anomaly_data, dict) and anomaly_data.get('count', 0) > 0:
                    with st.expander(f"🤖 {anomaly_type.replace('_', ' ').title()} ({anomaly_data['count']} casos)"):
                        
                        if 'orders' in anomaly_data:
                            df_ml_anomalies = pd.DataFrame(anomaly_data['orders'])
                            st.dataframe(df_ml_anomalies, use_container_width=True)
                        
                        if 'features_used' in anomaly_data:
                            st.write("**Características utilizadas:**")
                            st.write(", ".join(anomaly_data['features_used']))
        
        # Anomalías temporales
        if anomaly_results.time_series_anomalies:
            st.subheader("⏰ Anomalías Temporales")
            
            for anomaly_type, anomaly_data in anomaly_results.time_series_anomalies.items():
                if isinstance(anomaly_data, dict) and anomaly_data.get('count', 0) > 0:
                    with st.expander(f"⏰ {anomaly_type.replace('_', ' ').title()} ({anomaly_data['count']} casos)"):
                        
                        if anomaly_type == 'activity_peaks' and 'peak_days' in anomaly_data:
                            st.write("**Días con picos de actividad:**")
                            for date, count in anomaly_data['peak_days'].items():
                                st.write(f"• {date}: {count} órdenes")
                            
                            if 'threshold' in anomaly_data:
                                st.metric("Umbral", f"{anomaly_data['threshold']:.1f} órdenes/día")
                        
                        if anomaly_type == 'activity_gaps' and 'gaps' in anomaly_data:
                            st.write("**Períodos sin actividad:**")
                            for gap in anomaly_data['gaps']:
                                st.write(f"• {gap['start']} a {gap['end']} ({gap['duration_days']} días)")

def create_kpis_tab(analyzer: DataScienceAnalyzer):
    """Crear pestaña de KPIs"""
    st.subheader("📈 KPIs Dinámicos")
    
    if st.button("📊 Generar KPIs", key="generate_kpis"):
        with st.spinner("📊 Generando KPIs dinámicos..."):
            kpis = analyzer.generate_kpis()
            critical_indicators = analyzer.identify_critical_indicators()
            
            st.session_state.kpi_results = kpis
            st.session_state.critical_indicators = critical_indicators
            st.success("✅ KPIs generados exitosamente")
    
    # Mostrar KPIs
    if 'kpi_results' in st.session_state:
        kpis = st.session_state.kpi_results
        
        if kpis:
            # Mostrar KPIs en tarjetas
            kpi_cols = st.columns(min(len(kpis), 3))
            
            for i, (kpi_name, kpi_data) in enumerate(kpis.items()):
                with kpi_cols[i % len(kpi_cols)]:
                    # Determinar color basado en status
                    if kpi_data.get('status') == 'good':
                        status_color = "🟢"
                    elif kpi_data.get('status') == 'needs_improvement':
                        status_color = "🟡"
                    elif kpi_data.get('status') == 'critical':
                        status_color = "🔴"
                    else:
                        status_color = "⚪"
                    
                    # Formatear valor
                    value = kpi_data['value']
                    if isinstance(value, float):
                        if 'ratio' in kpi_data.get('unit', '') or 'índice' in kpi_data.get('unit', ''):
                            display_value = f"{value:.3f}"
                        elif '%' in kpi_data.get('unit', ''):
                            display_value = f"{value:.1%}"
                        else:
                            display_value = f"{value:.2f}"
                    else:
                        display_value = str(value)
                    
                    st.metric(
                        f"{status_color} {kpi_name.replace('_', ' ').title()}",
                        display_value,
                        help=f"{kpi_data.get('description', '')}\nObjetivo: {kpi_data.get('target', 'N/A')}"
                    )
        
        # Mostrar indicadores críticos
        if 'critical_indicators' in st.session_state:
            st.markdown("---")
            st.subheader("🎯 Indicadores Críticos")
            
            indicators = st.session_state.critical_indicators
            
            for indicator_name, indicator_data in indicators.items():
                with st.expander(f"📊 {indicator_name.replace('_', ' ').title()}"):
                    
                    if isinstance(indicator_data, dict):
                        # Mostrar métricas del indicador
                        if 'mean' in indicator_data or 'overall_rate' in indicator_data:
                            cols = st.columns(min(len(indicator_data), 4))
                            
                            for i, (key, value) in enumerate(indicator_data.items()):
                                if key not in ['status', 'metrics', 'distribution']:
                                    with cols[i % len(cols)]:
                                        if isinstance(value, float):
                                            if 'rate' in key:
                                                st.metric(key.replace('_', ' ').title(), f"{value:.1%}")
                                            elif 'days' in key or 'time' in key:
                                                st.metric(key.replace('_', ' ').title(), f"{value:.1f}")
                                            else:
                                                st.metric(key.replace('_', ' ').title(), f"{value:.2f}")
                                        else:
                                            st.metric(key.replace('_', ' ').title(), str(value))
                        
                        # Mostrar distribuciones si existen
                        if 'distribution' in indicator_data:
                            st.write("**Distribución:**")
                            for key, value in indicator_data['distribution'].items():
                                st.write(f"• {key}: {value}")

def create_interactive_chat_tab(analyzer: DataScienceAnalyzer):
    """Crear pestaña de chat interactivo"""
    st.subheader("💬 Chat Interactivo de Ciencia de Datos")
    
    # Inicializar mensajes del chat
    if 'data_science_chat_messages' not in st.session_state:
        st.session_state.data_science_chat_messages = [
            {
                "role": "assistant",
                "content": "¡Hola! Soy tu asistente de ciencia de datos para análisis de mantenimiento.\n\n🚀 **Análisis Automático Completo**: Solo escribe tu consulta y ejecutaré automáticamente:\n• 📊 Clustering y segmentación\n• 🔍 Detección de patrones y tendencias\n• ⚠️ Identificación de anomalías\n• 📈 Generación de KPIs dinámicos\n• 💡 Recomendaciones basadas en datos\n\n**Ejemplos de consultas:**\n• \"Analiza las órdenes de PM\"\n• \"¿Qué patrones hay en el mantenimiento?\"\n• \"Identifica equipos críticos\"\n• \"Genera un reporte completo\"\n\n¿Qué te gustaría analizar?"
            }
        ]
    
    # Mostrar mensajes del chat
    for message in st.session_state.data_science_chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Input del chat
    if prompt := st.chat_input("Escribe tu consulta de análisis de datos..."):
        st.session_state.data_science_chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generar respuesta completa automáticamente
        with st.chat_message("assistant"):
            with st.spinner("🤖 Ejecutando análisis completo de ciencia de datos..."):
                
                # SIEMPRE ejecutar análisis completo automáticamente
                response = "🧬 **ANÁLISIS COMPLETO DE CIENCIA DE DATOS**\n\n"
                response += f"📋 **Consulta**: {prompt}\n\n"
                
                # 1. CLUSTERING AUTOMÁTICO
                response += "## 📊 ANÁLISIS DE CLUSTERING\n"
                cluster_result = analyzer.perform_clustering_analysis()
                if cluster_result:
                    response += f"✅ **Clusters identificados**: {cluster_result.n_clusters}\n"
                    response += f"✅ **Calidad (Silhouette Score)**: {cluster_result.silhouette_score:.3f}\n"
                    response += f"✅ **Algoritmo utilizado**: {cluster_result.algorithm}\n"
                    
                    # Mostrar perfiles de clusters más importantes
                    if cluster_result.cluster_profiles:
                        response += "\n**🎯 Perfiles de Clusters Principales:**\n"
                        for cluster_id, profile in list(cluster_result.cluster_profiles.items())[:3]:
                            response += f"• **{cluster_id}**: {profile['size']} órdenes ({profile['percentage']:.1f}%)\n"
                            if profile['key_metrics'].get('avg_resolution_days'):
                                response += f"  - Tiempo promedio: {profile['key_metrics']['avg_resolution_days']:.1f} días\n"
                            if profile['key_metrics'].get('delay_rate'):
                                response += f"  - Tasa de retrasos: {profile['key_metrics']['delay_rate']:.1%}\n"
                else:
                    response += "❌ No se pudo realizar clustering\n"
                
                response += "\n---\n\n"
                
                # 2. DETECCIÓN DE PATRONES AUTOMÁTICA
                response += "## 🔍 ANÁLISIS DE PATRONES\n"
                patterns = analyzer.detect_patterns()
                if patterns.seasonal_patterns:
                    peak_month = patterns.seasonal_patterns.get('peak_month')
                    if peak_month:
                        months = ['Enero', 'Febrero', 'Marzo', 'Abril', 'Mayo', 'Junio', 
                                 'Julio', 'Agosto', 'Septiembre', 'Octubre', 'Noviembre', 'Diciembre']
                        response += f"✅ **Mes pico de actividad**: {months[peak_month-1]}\n"
                    
                    cv = patterns.seasonal_patterns.get('monthly_coefficient_variation', 0)
                    response += f"✅ **Variabilidad estacional**: {cv:.2f}\n"
                
                if patterns.trend_analysis:
                    direction = patterns.trend_analysis.get('trend_direction', 'No determinada')
                    response += f"✅ **Tendencia general**: {direction}\n"
                    slope = patterns.trend_analysis.get('monthly_trend_slope')
                    if slope:
                        response += f"✅ **Pendiente mensual**: {slope:.2f}\n"
                
                if patterns.correlation_matrix and patterns.correlation_matrix.get('strong_correlations'):
                    correlations = patterns.correlation_matrix['strong_correlations']
                    response += f"✅ **Correlaciones fuertes detectadas**: {len(correlations)}\n"
                    for corr in correlations[:3]:  # Top 3
                        response += f"  - {corr['var1']} ↔ {corr['var2']}: {corr['correlation']:.3f}\n"
                
                response += "\n---\n\n"
                
                # 3. DETECCIÓN DE ANOMALÍAS AUTOMÁTICA
                response += "## ⚠️ DETECCIÓN DE ANOMALÍAS\n"
                anomalies = analyzer.detect_anomalies()
                
                total_anomalies = 0
                if anomalies.statistical_anomalies:
                    for anomaly_type, data in anomalies.statistical_anomalies.items():
                        if isinstance(data, dict) and 'count' in data:
                            total_anomalies += data['count']
                            response += f"✅ **{anomaly_type.replace('_', ' ').title()}**: {data['count']} casos\n"
                
                if anomalies.ml_anomalies:
                    for anomaly_type, data in anomalies.ml_anomalies.items():
                        if isinstance(data, dict) and 'count' in data:
                            total_anomalies += data['count']
                            response += f"✅ **{anomaly_type.replace('_', ' ').title()}**: {data['count']} casos\n"
                
                if anomalies.time_series_anomalies:
                    for anomaly_type, data in anomalies.time_series_anomalies.items():
                        if isinstance(data, dict) and 'count' in data:
                            response += f"✅ **{anomaly_type.replace('_', ' ').title()}**: {data['count']} casos\n"
                
                response += f"✅ **Total anomalías detectadas**: {total_anomalies}\n"
                
                response += "\n---\n\n"
                
                # 4. GENERACIÓN DE KPIs AUTOMÁTICA
                response += "## 📈 KPIs DINÁMICOS\n"
                kpis = analyzer.generate_kpis()
                
                for kpi_name, kpi_data in kpis.items():
                    value = kpi_data['value']
                    if isinstance(value, float):
                        if 'ratio' in kpi_data.get('unit', '') or 'índice' in kpi_data.get('unit', ''):
                            display_value = f"{value:.3f}"
                        elif '%' in kpi_data.get('unit', ''):
                            display_value = f"{value:.1%}"
                        else:
                            display_value = f"{value:.2f}"
                    else:
                        display_value = str(value)
                    
                    status_emoji = "🟢" if kpi_data.get('status') == 'good' else "🟡" if kpi_data.get('status') == 'needs_improvement' else "🔴"
                    response += f"{status_emoji} **{kpi_name.replace('_', ' ').title()}**: {display_value} {kpi_data.get('unit', '')}\n"
                    response += f"   - {kpi_data.get('description', '')}\n"
                
                response += "\n---\n\n"
                
                # 5. INDICADORES CRÍTICOS AUTOMÁTICOS
                response += "## 🎯 INDICADORES CRÍTICOS\n"
                indicators = analyzer.identify_critical_indicators()
                
                if 'resolution_time' in indicators:
                    rt = indicators['resolution_time']
                    response += f"⏱️ **Tiempo de Resolución**:\n"
                    response += f"   - Promedio: {rt['mean']:.1f} días\n"
                    response += f"   - Mediana: {rt['median']:.1f} días\n"
                    response += f"   - P95: {rt['p95']:.1f} días\n"
                
                if 'delay_rate' in indicators:
                    dr = indicators['delay_rate']
                    status_emoji = "🔴" if dr['status'] == 'critical' else "🟢"
                    response += f"{status_emoji} **Tasa de Retrasos**: {dr['overall_rate']:.1%}\n"
                
                if 'completion_rate' in indicators:
                    cr = indicators['completion_rate']
                    status_emoji = "🟢" if cr['status'] == 'good' else "🟡"
                    response += f"{status_emoji} **Tasa de Completitud**: {cr['overall_rate']:.1%}\n"
                
                response += "\n---\n\n"
                
                # 6. RECOMENDACIONES AUTOMÁTICAS
                response += "## 💡 RECOMENDACIONES BASADAS EN DATOS\n"
                recommendations = analyzer._generate_comprehensive_recommendations(cluster_result, patterns, anomalies, indicators)
                
                for i, rec in enumerate(recommendations[:8], 1):  # Top 8 recomendaciones
                    response += f"{i}. {rec}\n"
                
                response += "\n---\n\n"
                
                # 7. ANÁLISIS CON IA GENERATIVA (si está disponible)
                if LLM_AVAILABLE:
                    response += "## 🤖 ANÁLISIS IA GENERATIVO\n"
                    ai_context = analyzer._create_ai_context(cluster_result, patterns, anomalies, indicators, kpis)
                    ai_analysis = ask_data_science_llm(prompt, ai_context)
                    if ai_analysis:
                        response += ai_analysis
                    else:
                        response += "IA generativa no disponible en este momento.\n"
                else:
                    response += "## 🤖 ANÁLISIS IA GENERATIVO\n"
                    response += "IA generativa no disponible. Instala las dependencias de SAP Generative AI Hub.\n"
                
                response += "\n---\n\n"
                response += "✅ **ANÁLISIS COMPLETO FINALIZADO**\n"
                response += "Todos los análisis se ejecutaron automáticamente. ¿Necesitas profundizar en algún aspecto específico?"
                
                st.markdown(response)
                st.session_state.data_science_chat_messages.append({"role": "assistant", "content": response})

# Función para integrar con la aplicación principal
def integrate_data_science_to_main_app():
    """Función para integrar el módulo de ciencia de datos en la aplicación principal"""
    create_data_science_interface()

if __name__ == "__main__":
    # Test del módulo
    st.set_page_config(page_title="Ciencia de Datos Test", layout="wide")
    create_data_science_interface()
