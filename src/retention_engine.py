import pandas as pd


def get_recommendation(churn_prob, top_driver):
    if churn_prob >= 0.7:
        risk_level = 'High'
    elif churn_prob >= 0.4:
        risk_level = 'Medium'
    else:
        risk_level = 'Low'
    driver_map = {'Contract': 'Contract', 'Tenure': 'Loyalty/Tenure',
        'Monthly Charges': 'Pricing', 'Total Charges': 'Pricing',
        'Internet Service': 'Service Quality', 'Online Security':
        'Service Value (Add-ons)', 'Tech Support':
        'Service Value (Add-ons)', 'Dependents': 'Demographic', 'Partner':
        'Demographic', 'Paperless Billing': 'Engagement', 'Payment Method':
        'Engagement'}
    category = 'Other'
    for key, val in driver_map.items():
        if key in top_driver:
            category = val
            break
    action = 'Monitor'
    reasoning = 'Standard retention path.'
    if risk_level == 'High':
        if category == 'Contract':
            action = 'Offer 1-Year Contract with 20% Discount'
            reasoning = (
                'Immediate lock-in required. High discount justified by CLTV risk.'
                )
        elif category == 'Pricing':
            action = 'Review Usage & Offer Downgrade/Bundle'
            reasoning = 'Price sensitivity detected. Downsell to retain.'
        elif category == 'Service Quality':
            action = 'Priority Tech Support Call + Bill Credit'
            reasoning = (
                'Potential dissatisfaction with Fiber/DSL. Service recovery needed.'
                )
        elif category == 'Service Value (Add-ons)':
            action = 'Bundle Security/Backup for Free for 3 Months'
            reasoning = 'Increase stickiness by subsidizing add-ons.'
        elif category == 'Demographic':
            action = "Send 'Family & Friends' Referral Offer"
            reasoning = 'Single users churn more. Incentivize network effects.'
        else:
            action = 'Personalized Retention Call'
            reasoning = (
                'High risk with complex driver. Human intervention needed.')
    elif risk_level == 'Medium':
        if category == 'Contract':
            action = 'Highlight Benefits of Long-Term Plan (Email)'
            reasoning = 'Nudge towards contract without deep discount.'
        elif category == 'Loyalty/Tenure':
            action = "Onboarding 'Health Check' Email"
            reasoning = (
                'New customer at risk. Ensure they know how to use service.')
        elif category == 'Service Quality':
            action = 'Automated Service Diagnostic Check'
            reasoning = 'Proactive check to prevent escalation to High risk.'
        else:
            action = "Send Targeted 'Did You Know?' Newsletter"
            reasoning = 'maintain engagement.'
    elif risk_level == 'Low':
        action = 'No Action / Loyalty Rewards Program'
        reasoning = "Customer is safe. Don't wake sleeping dogs."
    return {'Risk Level': risk_level, 'Driver Category': category,
        'Recommended Action': action, 'Logic': reasoning}


def run_test_scenarios():
    scenarios = [(0.85, 'Contract_Month-to-month'), (0.75,
        'Internet Service_Fiber optic'), (0.72, 'Monthly Charges'), (0.6,
        'Tenure Months'), (0.55, 'Online Security_No'), (0.2, 'Tenure Months')]
    results = []
    print(f"{'Prob':<6} | {'Driver':<30} | {'Risk':<6} | {'Action'}")
    print('-' * 100)
    for prob, driver in scenarios:
        rec = get_recommendation(prob, driver)
        print(
            f"{prob:<6.2f} | {driver:<30} | {rec['Risk Level']:<6} | {rec['Recommended Action']}"
            )
        results.append({'Probability': prob, 'Driver': driver, **rec})
    return pd.DataFrame(results)


if __name__ == '__main__':
    run_test_scenarios()
