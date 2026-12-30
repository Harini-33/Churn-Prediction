import streamlit as st
import pandas as pd
import numpy as np
import io
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor


def render_ppt_tab(df):
    st.markdown(
        """
        <style>
        .slide-container {
            background-color: #ffffff;
            padding: 40px 50px;
            min-height: 550px;
            margin-bottom: 20px;
            position: relative;
            border-top: 5px solid #002244; /* McKinsey Navy Blue Top Border */
            border-left: 1px solid #e0e0e0;
            border-right: 1px solid #e0e0e0;
            border-bottom: 1px solid #e0e0e0;
        }
        .slide-title {
            font-size: 28px !important;
            font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
            font-weight: 600;
            color: #002244; /* McKinsey Navy Blue */
            line-height: 1.25;
            margin-bottom: 15px;
            letter-spacing: -0.5px;
        }
        .separator {
            border-bottom: 2px solid #002244;
            margin-bottom: 20px;
        }
        .accent-bar {
            border-bottom: 4px solid #FFE135; /* Nano Banana Yellow Accent */
            margin-bottom: 30px;
            width: 60px;
        }
        .slide-content {
            font-size: 16px;
            color: #333333;
            line-height: 1.6;
            margin-bottom: 10px;
        }
        .slide-bullet {
            margin-bottom: 16px;
            padding-left: 15px;
            position: relative;
            font-size: 16px;
            color: #333333;
            font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        }
        .slide-bullet::before {
            content: '■';
            color: #002244;
            position: absolute;
            left: 0;
            top: -1px;
            font-size: 10px;
        }
        .slide-footer {
            font-size: 10px;
            color: #888888;
            position: absolute;
            bottom: 20px;
            left: 50px;
            font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        }
        .slide-page-num {
            font-size: 10px;
            color: #888888;
            position: absolute;
            bottom: 20px;
            right: 50px;
            font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
            font-weight: bold;
        }
        .highlight {
            font-weight: 600;
            color: #002244;
        }
        </style>
    """
        , unsafe_allow_html=True)
    slides_data = [{'title':
        'Predictive Customer Retention via Advanced Machine Learning',
        'content': [
        'Context: Customer attrition remains a primary depressant on top-line revenue growth across the telecommunications sector.'
        ,
        'Academic Objective: Transition analytical frameworks from reactive descriptive statistics to proactive, machine learning-driven churn prevention.'
        ,
        'Methodology: Development of a dual-model architecture (XGBoost for classification, Ridge Regression for CLTV) applied to a Telco dataset.'
        ,
        "Deliverable: A fully functional, full-stack application ('Command Center') that operationalizes predictive insights in real-time."
        ]}, {'title':
        'Abstract & Problem Statement: Solving the pervasive corporate challenge of customer churn'
        , 'content': [
        'The Problem: Every major corporation faces the critical issue of churn, spending millions annually to retain their user base.'
        ,
        'Project Selection Rationale: By tackling a universal, high-impact business problem, we demonstrate direct value and enhance our professional portfolios.'
        ,
        "Our Approach: We constructed an end-to-end pipeline that not only scores flight risk but dynamically computes the 'Next Best Action' (NBA)."
        ,
        'Academic Significance: This project demonstrates end-to-end data science lifecycle management, from raw EDA to a deployed interactive interface.'
        ]}, {'title':
        'Dataset Foundation: Leveraging a highly competitive real-time data environment'
        , 'content': [
        'Basis: The models evaluate a robust IBM Telco dataset originally deployed in a 2025 competitive cash-prize data science challenge.'
        ,
        'Real-World Complexity: The use of this real-time dataset ensures our models are tested against genuine, messy corporate data.'
        ,
        'Demographic Vectors: The data incorporates 7,000+ subscriber records spanning Gender, Senior Citizen classification, and household structures.'
        ,
        'Preprocessing Hurdles: Extensive data imputation, SMOTE for severe class imbalance, categorical encoding, and feature scaling were required.'
        ]}, {'title':
        'Exploratory Data Analysis (EDA) Insight 1: Contract mechanics determine structural risk'
        , 'content': [
        "Observation: Bivariate analysis indicates that subscribers on 'Month-to-month' agreements churn at structurally disproportionate rates."
        ,
        'Contrast: Customers bound by 1-year and 2-year contracts exhibit powerful long-term retention dynamics.'
        ,
        'Academic Implication: Feature importance ranking consistently confirms Contract type as the primary node in decision tree architectures.'
        ,
        'Application: The final dashboard explicitly flags month-to-month subscribers approaching critical defection horizons.'
        ]}, {'title':
        'Exploratory Data Analysis (EDA) Insight 2: Service bundling acts as a critical mitigant'
        , 'content': [
        "Observation: Subscribers lacking 'Tech Support' and 'Online Security' comprise a majority share of the churned cohort."
        ,
        'Hypothesis: Unresolved technical friction rapidly converts to defection when support structures are inaccessible.'
        ,
        'Strategic Pivot: Bundling basic Tech Support into high-tier internet packages algorithmically drives product stickiness.'
        ,
        "Application: Our 'Next Best Action' engine mathematically simulates the risk reduction achieved by injecting these specific add-ons."
        ]}, {'title':
        'Algorithmic Architecture [1/2]: Extreme Gradient Boosting (XGBoost) for Classification'
        , 'content': [
        'Algorithm Selection: We deployed XGBoost for the primary churn prediction task due to its state-of-the-art performance on structured tabular data.'
        ,
        'Rationale: As an ensemble learning method, XGBoost builds sequential decision trees, natively capturing complex, non-linear feature interactions.'
        ,
        'Implementation details: We utilized GridSearchCV for hyperparameter tuning, optimizing learning rate, max depth, and regularization (L1/L2).'
        ,
        "Output mechanism: The algorithm generates a calibrated probabilistic score (0.0 to 1.0) representing the exact 'Flight Risk' of every user."
        ]}, {'title':
        'Algorithmic Architecture [2/2]: Ridge Regression for Customer Lifetime Value (CLTV)'
        , 'content': [
        'Algorithm Selection: We utilized a regularized linear model (Ridge Regression / L2 Penalty) to forecast the continuous variable of total lifetime value.'
        ,
        'Rationale: Ridge regression provides stable coefficients in the presence of multicollinearity between financial features (e.g., Monthly Charges vs. Tenure).'
        ,
        'Implementation details: The model was trained to learn the underlying financial features of profitable, high-tenure accounts.'
        ,
        "Synergy: The classification (churn) and regression (CLTV) models operate in tandem to populate the 'Action Matrix', isolating high-value, high-risk targets."
        ]}, {'title':
        'Model Validation & Efficacy: XGBoost achieves dominant Precision on identifying defectors'
        , 'content': [
        "Metric Focus: We explicitly optimized the model for Precision over Recall to minimize 'false positives' and ensure maximum cost-efficiency in hypothetical retention campaigns."
        ,
        'Performance metrics: The tuned XGBoost model achieves an 85% Precision rate on the holdout test set.'
        ,
        'Discriminative Ability: The Receiver Operating Characteristic (ROC-AUC) curve confirms the model successfully separates churn classes well beyond baseline random chance.'
        ,
        'Validation Methodology: Rigorous K-Fold cross-validation was implemented to guarantee mathematical robustness and prevent data leakage.'
        ]}, {'title':
        'Model Interpretability: Decoding the algorithmic drivers via SHAP Value Analysis'
        , 'content': [
        "Methodology: We utilized SHAP (SHapley Additive exPlanations) values to break open the 'black box' and decode exactly how the XGBoost model weighted specific variables."
        ,
        'Primary Driver (Negative): Extended Tenure. Historical longevity is the strongest predictor of continued retention.'
        ,
        'Primary Driver (Positive): Month-to-Month Contract. The strongest explicit indicator that a customer is structurally positioned to defect.'
        ,
        'Secondary Driver (Positive): Total Monthly Charges. Sudden price escalation acts as an immediate trigger for cancellation probability.'
        ]}, {'title':
        'The Prescriptive Engine: Transitioning from predictive scoring to Next Best Action (NBA)'
        , 'content': [
        'The Academic Gap: Identifying that a customer will defect is insufficient; data science must prescribe actionable interventions.'
        ,
        'The Solution: We engineered an NBA component that ingests a high-risk user profile and mathematically simulates alternative realities.'
        ,
        "Mechanics: It hypothetically alters the user's contract or service add-ons, pushes the profile back through the XGBoost pipeline, and recalculates risk."
        ,
        "Output: It prescribes the exact operational lever (e.g., 'Offer 1-Year Contract') that mathematically minimizes that specific user's flight risk."
        ]}, {'title':
        'Project Deliverable: Equipping end-users with a guided, interactive combat interface'
        , 'content': [
        "Deployment Medium: The algorithms are surfaced via a Streamlit-powered 'Command Center' designed for non-technical users."
        ,
        'Triage Interface: Users input a Customer ID and instantly receive the associated 360-profile, visual Flight Risk dial, and predicted CLTV.'
        ,
        "Guided Execution: The NBA engine displays a bright green 'Recommended Action' highlighting the mathematically optimal retention tactic."
        ,
        "Dynamic Simulation: We built a 'Test New Ideas' module allowing users to interactively simulate the impact of various negotiation tactics in real time."
        ]}, {'title': 'Presentation Team & Academic Oversight', 'content':
        [
        "This predictive retention 'Command Center' was engineered and formulated as a final year academic project."
        ,
        'Presented To: Dr. A. Gnana Sagaya Raj - Assistant Professor, Dept. Computer Science and Data Science.'
        ,
        'Presented By: A. Rajya Lakshmi (22491A4401), P. Sruthi (22491A4433), S. Venkata Harini Vengamamba (22491A4447), T. Venkata Sateesh (22491A4450), Sk. Mohammed Firrdouuss (22491A44A5), Y. Simhadri (23495A4401).'
        ]}, {'title':
        'Conclusion & Future Scope: Expanding the analytical framework',
        'content': [
        'Project Summary: We successfully transitioned raw Telco data into a deployed, predictive, and prescriptive web application.'
        ,
        'Limitation 1: The current model relies on static snapshot data; future iterations should incorporate time-series behavioral data.'
        ,
        'Limitation 2: The NBA engine currently utilizes heuristic perturbation; future scope includes Reinforcement Learning for offer optimization.'
        ,
        'Final Thought: This project demonstrates the profound capability of machine learning to bridge the gap between raw data and operational business strategy.'
        ]}]
    st.markdown(
        '<div style="display: flex; align-items: center; margin-bottom: 1.5rem;"><svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#002244" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="margin-right: 12px;"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect><line x1="3" y1="9" x2="21" y2="9"></line><line x1="9" y1="21" x2="9" y2="9"></line></svg><h2 style="margin: 0; color: #002244;">Project Presentation Deck</h2></div>'
        , unsafe_allow_html=True)
    st.write(
        'A professional, McKinsey & Co. formatted presentation of the entire project lifecycle, insights, and technical solutions. Click through the slides below or download the native PPTX formatted file.'
        )
    col1, col2 = st.columns([1, 1])

    def generate_pptx():
        prs = Presentation()
        blank_slide_layout = prs.slide_layouts[6]
        for idx, slide_info in enumerate(slides_data):
            slide = prs.slides.add_slide(blank_slide_layout)
            txBox_title = slide.shapes.add_textbox(Inches(0.5), Inches(0.4),
                Inches(9), Inches(1))
            tf_title = txBox_title.text_frame
            tf_title.word_wrap = True
            p_title = tf_title.paragraphs[0]
            p_title.text = slide_info['title']
            p_title.font.bold = True
            p_title.font.size = Pt(22)
            p_title.font.name = 'Arial'
            p_title.font.color.rgb = RGBColor(0, 34, 68)
            slide.shapes.add_connector(1, Inches(0.5), Inches(1.2), Inches(
                9.5), Inches(1.2)).line.color.rgb = RGBColor(0, 34, 68)
            connector = slide.shapes.add_connector(1, Inches(0.5), Inches(
                1.25), Inches(1.5), Inches(1.25))
            connector.line.color.rgb = RGBColor(255, 225, 53)
            connector.line.width = Pt(3)
            txBox_content = slide.shapes.add_textbox(Inches(0.5), Inches(
                1.8), Inches(9), Inches(4.5))
            tf_content = txBox_content.text_frame
            tf_content.word_wrap = True
            for i, bullet in enumerate(slide_info['content']):
                if i == 0:
                    p_content = tf_content.paragraphs[0]
                else:
                    p_content = tf_content.add_paragraph()
                p_content.text = bullet
                p_content.font.size = Pt(16)
                p_content.font.name = 'Arial'
                p_content.font.color.rgb = RGBColor(51, 51, 51)
                p_content.level = 0
            txBox_footer = slide.shapes.add_textbox(Inches(0.5), Inches(6.8
                ), Inches(4), Inches(0.5))
            p_footer = txBox_footer.text_frame.paragraphs[0]
            p_footer.text = ''
            p_footer.font.size = Pt(10)
            p_footer.font.color.rgb = RGBColor(136, 136, 136)
            txBox_page = slide.shapes.add_textbox(Inches(9), Inches(6.8),
                Inches(0.7), Inches(0.5))
            p_page = txBox_page.text_frame.paragraphs[0]
            p_page.text = str(idx + 1)
            p_page.font.size = Pt(10)
            p_page.font.color.rgb = RGBColor(136, 136, 136)
        ppt_io = io.BytesIO()
        prs.save(ppt_io)
        ppt_io.seek(0)
        return ppt_io
    pptx_file = generate_pptx()
    with col1:
        st.download_button(label='Download Presentation (.pptx)', data=
            pptx_file, file_name='Churn_Prediction_Analysis.pptx',
            mime=
            'application/vnd.openxmlformats-officedocument.presentationml.presentation'
            , use_container_width=True)
    st.markdown('<hr>', unsafe_allow_html=True)
    if 'ppt_current_slide' not in st.session_state:
        st.session_state.ppt_current_slide = 1

    def go_next():
        if st.session_state.ppt_current_slide < len(slides_data):
            st.session_state.ppt_current_slide += 1

    def go_prev():
        if st.session_state.ppt_current_slide > 1:
            st.session_state.ppt_current_slide -= 1
    ctrl1, ctrl2, ctrl3 = st.columns([1, 2, 1])
    with ctrl1:
        st.button('Previous Slide', on_click=go_prev, disabled=st.
            session_state.ppt_current_slide == 1, use_container_width=True)
    with ctrl2:
        st.markdown(
            f"<div style='text-align: center; color: #888;'>Slide {st.session_state.ppt_current_slide} of {len(slides_data)}</div>"
            , unsafe_allow_html=True)
    with ctrl3:
        st.button('Next Slide', on_click=go_next, disabled=st.session_state
            .ppt_current_slide == len(slides_data), use_container_width=True)
    current_idx = st.session_state.ppt_current_slide - 1
    slide_data = slides_data[current_idx]
    html_content = f"""
    <div class="slide-container">
        <div class="slide-title">{slide_data['title']}</div>
        <div class="separator"></div>
        <div class="accent-bar"></div>
    """
    for b in slide_data['content']:
        html_content += f'<div class="slide-bullet">{b}</div>'
    html_content += f"""
        <div class="slide-footer"></div>
        <div class="slide-page-num">{current_idx + 1}</div>
    </div>
    """
    st.markdown(html_content, unsafe_allow_html=True)
