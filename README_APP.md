# 🔧 Maintenance Dashboard - TERNIUM
## Industrial Maintenance Data Analysis Platform

A comprehensive Streamlit-based web application for analyzing and visualizing maintenance data from HANA Cloud database, featuring AI-powered chat interfaces and intelligent data analysis capabilities.

---

## 🎯 Overview

This application provides an integrated platform for maintenance teams at TERNIUM to:
- Analyze maintenance orders and equipment data
- Generate intelligent insights using AI
- Create dynamic visualizations and charts
- Chat with data using natural language processing
- Monitor KPIs and maintenance performance

---

## 🚀 Features

### 📊 **Main Dashboard**
- **Data Loading**: Connects to HANA Cloud database to load maintenance orders and equipment data
- **Interactive Filters**: Filter data by date range, company, center, order class, criticality, and status
- **KPI Cards**: Display key metrics like total orders, equipment count, open orders, and recent activity
- **Analytics Charts**: 
  - Monthly evolution of maintenance orders
  - Orders distribution by class and status
  - Equipment criticality analysis
  - Resolution time analysis
- **Data Tables**: Browse detailed maintenance orders and equipment information
- **Caching System**: Local data caching for improved performance

### 🤖 **Universal Chat** (AI-Powered)
- **Intelligent Intent Detection**: Automatically determines whether user needs analysis, charts, or both
- **Natural Language Processing**: Ask questions in plain English
- **Dynamic Response Generation**: Provides text analysis, visualizations, or combined responses
- **Context-Aware**: Understands maintenance domain terminology and concepts

### 🧠 **Advanced AI Chat**
- **Generative AI Integration**: Uses SAP Generative AI Hub for intelligent analysis
- **Machine Learning Features**:
  - Automatic clustering of maintenance patterns
  - Anomaly detection with ML algorithms
  - Component and failure analysis
  - Predictive insights for optimization
- **Comprehensive Analysis**: Combines AI reasoning with real data insights

### 📈 **Chat KPI** (Smart Visualizations)
- **AI-Generated Charts**: Describe what you want to see, and AI creates the appropriate visualization
- **Multiple Chart Types**: Bar charts, pie charts, line graphs, histograms, scatter plots
- **Intelligent Data Processing**: Automatically aggregates and prepares data for visualization
- **Interactive Configuration**: View and modify chart settings

### 🚀 **Optimized Data Science**
- **All-in-One Analysis**: Complete analysis in a single query
- **Fast Processing**: Optimized for speed and efficiency
- **Pattern Recognition**: Automatic identification of trends and distributions
- **Real-time KPIs**: Dynamic calculation of maintenance metrics
- **Contextual Visualizations**: Charts generated based on analysis context

---

## 🏗️ Technical Architecture

### **Backend Components**
- **Database Connection**: HANA Cloud integration using `hdbcli`
- **Data Processing**: Pandas for data manipulation and analysis
- **Machine Learning**: Scikit-learn for clustering and anomaly detection
- **AI Integration**: SAP Generative AI Hub for intelligent analysis

### **Frontend Components**
- **Framework**: Streamlit for web interface
- **Visualizations**: Plotly for interactive charts and graphs
- **UI Components**: Custom Streamlit components and layouts
- **State Management**: Session state for data persistence

### **Data Models**
- **MaintenanceOrder**: Complete maintenance order structure
- **Equipment**: Equipment information and criticality data
- **ChartConfig**: Dynamic chart configuration system
- **UniversalResponse**: AI response classification and handling

---

## 📋 Data Structure

### **Maintenance Orders Table**
- Order information (ID, class, status, dates)
- Equipment associations and technical locations
- Planning groups and work centers
- Reservation and notification details
- Modification tracking and history

### **Equipment Table**
- Equipment codes and descriptions
- Technical locations and object types
- Criticality levels and classifications
- Maintenance associations

---

## 🔧 Configuration

### **Database Configuration**
```python
HANA_CONFIG = {
    'address': 'your-hana-address.hanacloud.ondemand.com',
    'port': 443,
    'user': 'your-username',
    'password': 'your-password',
    'encrypt': True
}
```

### **Environment Variables**
```env
# SAP Generative AI Hub
AICORE_AUTH_URL=""
AICORE_CLIENT_ID=""
AICORE_CLIENT_SECRET=""
AICORE_BASE_URL=""
AICORE_RESOURCE_GROUP="default"

# Model Configuration
MODEL_NAME=gpt-4.1
MODEL_TEMPERATURE=0.1

# HANA Database
HANA_ADDRESS=""
HANA_PORT="443"
HANA_USER=""
HANA_PASSWORD=""
HANA_ENCRYPT="True"
```

---

## 🚀 Getting Started

### **Prerequisites**
- Python 3.8+
- HANA Cloud database access
- SAP Generative AI Hub access (optional)

### **Installation**
1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure environment variables in `.env` file
4. Run the application:
   ```bash
   streamlit run app.py
   ```

### **First Usage**
1. Launch the application
2. Go to the Dashboard tab
3. Click "Update Data" to load data from HANA
4. Use filters to explore your data
5. Try the AI chat interfaces for intelligent analysis

---

## 📊 Use Cases

### **For Maintenance Managers**
- Monitor overall maintenance performance
- Identify bottlenecks and delays
- Analyze equipment criticality
- Track completion rates and efficiency

### **For Maintenance Planners**
- Review planning group performance
- Analyze order distributions and patterns
- Identify optimization opportunities
- Generate reports and insights

### **For Data Analysts**
- Explore maintenance data patterns
- Create custom visualizations
- Perform advanced analytics
- Generate predictive insights

### **For Operations Teams**
- Quick data queries using natural language
- Real-time KPI monitoring
- Equipment status tracking
- Maintenance trend analysis

---

## 🔍 Key Capabilities

### **Data Analysis**
- ✅ Load and process large maintenance datasets
- ✅ Real-time filtering and aggregation
- ✅ Statistical analysis and pattern recognition
- ✅ Anomaly detection and outlier identification

### **Visualization**
- ✅ Interactive charts and graphs
- ✅ Dynamic KPI dashboards
- ✅ Custom visualization generation
- ✅ Export capabilities for reports

### **AI Integration**
- ✅ Natural language query processing
- ✅ Intelligent response generation
- ✅ Context-aware analysis
- ✅ Predictive insights and recommendations

### **Performance**
- ✅ Local data caching for speed
- ✅ Optimized database queries
- ✅ Efficient data processing
- ✅ Scalable architecture

---

## 🛠️ Modules Overview

| Module | Purpose | Key Features |
|--------|---------|-------------|
| `app.py` | Main application | Dashboard, data loading, navigation |
| `chat.py` | Basic AI chat | Question answering, data queries |
| `chat_kpi.py` | Smart visualizations | AI-generated charts, dynamic KPIs |
| `chat_universal.py` | Universal interface | Intent detection, unified responses |
| `chat_advanced_ai.py` | Advanced AI features | ML analysis, clustering, predictions |
| `chat_data_science_optimized.py` | Optimized analysis | Fast processing, comprehensive insights |
| `data_science.py` | Core analytics | Data processing, statistical analysis |

---

## 🎯 Business Value

### **Operational Efficiency**
- Reduce time spent on manual data analysis
- Quick access to maintenance insights
- Automated report generation
- Streamlined decision-making process

### **Data-Driven Decisions**
- Evidence-based maintenance planning
- Performance optimization opportunities
- Resource allocation insights
- Predictive maintenance capabilities

### **User Experience**
- Intuitive web interface
- Natural language interaction
- Self-service analytics
- Real-time data access

---

## 🔒 Security Features

- Environment variable configuration for sensitive data
- Secure database connections with encryption
- Session-based data management
- Input validation and error handling

---

## 📈 Performance Optimization

- **Caching Strategy**: Local file caching for frequently accessed data
- **Batch Processing**: Efficient data loading with configurable chunk sizes
- **Query Optimization**: Optimized SQL queries for large datasets
- **Memory Management**: Efficient DataFrame processing and storage

---

## 🤝 Support

For technical support or feature requests, please refer to the documentation or contact the development team.

---

**Built with ❤️ for TERNIUM maintenance teams**

*Streamlit • Python • HANA Cloud • SAP Generative AI Hub*
