
import streamlit as st
import copilot

# Page configuration
st.set_page_config(
    page_title="Tata Play Copilot",
    page_icon="📺",
    layout="wide"
)

# Application title
st.title("📺 Tata Play Retention & Support Copilot")
st.caption("AI-powered customer retention and support analytics")

st.divider()

# Sidebar navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "Dashboard",
        "Subscriber Analytics",
        "Churn Prediction",
        "Customer Segmentation",
        "Revenue Analysis",
        "Support Tickets",
        "Policy Assistant",
        "Retention Briefs"
    ]
)

# 1. Dashboard
if page == "Dashboard":

    st.header("Business Overview")

    metrics = copilot.get_dashboard_metrics()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Subscribers", f"{metrics['total_subscribers']:,}")
    col2.metric("Churned Subscribers", f"{metrics['churned_subscribers']:,}")
    col3.metric("Active Subscribers", f"{metrics['active_subscribers']:,}")
    col4.metric("Average Recharge", f"₹{metrics['average_monthly_recharge']:,.2f}")

    st.divider()
    st.subheader("Monthly Revenue Overview")

    st.metric(
        "Total Monthly Recharge",
        f"₹{metrics['total_monthly_revenue']:,.2f}"
    )

    churn_rate = (
        metrics["churned_subscribers"] / metrics["total_subscribers"]
    ) * 100

    st.metric("Historical Churn Rate", f"{churn_rate:.2f}%")

    st.info(
        "Use the navigation menu to explore subscriber analytics, "
        "churn predictions, customer segments and support operations."
    )

# 2. Subscriber Analytics
elif page == "Subscriber Analytics":

    st.header("Subscriber Analytics")

    df = copilot.get_subscribers()

    search = st.text_input("Search Subscriber ID")

    if search:
        filtered_df = df[
            df["subscriber_id"].astype(str).str.contains(
                search, case=False, na=False
            )
        ]
    else:
        filtered_df = df

    st.metric("Total Records", len(filtered_df))

    st.dataframe(
        filtered_df,
        width="stretch",
        hide_index=True
    )

# 3. Churn Prediction
elif page == "Churn Prediction":

    st.header("Customer Churn Prediction")

    st.write(
        "Enter a Subscriber ID to predict the customer's "
        "churn risk using the trained Machine Learning model."
    )

    subscriber_id = st.text_input(
        "Enter Subscriber ID",
        placeholder="Example: TP00798"
    )

    if st.button("Predict Churn"):

        if not subscriber_id.strip():
            st.warning("Please enter a Subscriber ID.")

        else:
            result = copilot.predict_churn(
                subscriber_id.strip().upper()
            )

            if result is None:
                st.error("Subscriber ID not found.")

            else:
                st.subheader("Prediction Results")

                col1, col2, col3 = st.columns(3)

                col1.metric("Subscriber ID", result["subscriber_id"])

                col2.metric(
                    "Churn Probability",
                    f"{result['churn_probability'] * 100:.2f}%"
                )

                col3.metric("Risk Status", result["risk"])

                st.write(f"Model Threshold: {result['threshold']}")

                if result["risk"] == "Churn Risk":
                    st.warning("This subscriber is at risk of churn.")
                else:
                    st.success("This subscriber has low churn risk.")

# 4. Customer Segmentation
elif page == "Customer Segmentation":

    st.header("Customer Segmentation")

    segments = copilot.get_customer_segments()

    st.subheader("Customer Groups")

    col1, col2, col3, col4 = st.columns(4)

    for col, (_, row) in zip(
        [col1, col2, col3, col4],
        segments.iterrows()
    ):
        col.metric(
            row["segment_name"],
            int(row["customer_count"])
        )

    st.divider()
    st.subheader("Segment Summary")

    st.dataframe(
        segments,
        width="stretch",
        hide_index=True
    )

    st.subheader("View Customers by Segment")

    selected_segment = st.selectbox(
        "Select Customer Segment",
        segments["segment_name"].tolist()
    )

    customers = copilot.get_segment_subscribers(selected_segment)

    st.write("Selected Segment:", selected_segment)
    st.write("Total Customers:", len(customers))

    st.dataframe(
        customers,
        width="stretch",
        hide_index=True
    )

# 5. Revenue Analysis
elif page == "Revenue Analysis":

    st.header("Revenue Analysis")

    analysis = copilot.get_revenue_analysis()

    st.subheader("Revenue at Risk Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Priority Subscribers",
        analysis["total_priority_subscribers"]
    )

    col2.metric(
        "Average Churn Probability",
        f"{analysis['average_churn_probability'] * 100:.2f}%"
    )

    col3.metric(
        "Total Revenue at Risk",
        f"₹{analysis['total_revenue_at_risk']:,.2f}"
    )

    st.divider()
    st.subheader("Average Revenue at Risk")

    st.metric(
        "Per Priority Subscriber",
        f"₹{analysis['average_revenue_at_risk']:,.2f}"
    )

    st.divider()
    st.subheader("Priority Subscribers")

    st.dataframe(
        analysis["priority_subscribers"],
        width="stretch",
        hide_index=True
    )

# 6. Support Tickets
elif page == "Support Tickets":

    st.header("Support Tickets")

    tickets_df = copilot.get_support_tickets().copy()

    cat_col = next(
        (
            c for c in [
                "zero_shot",
                "few_shot",
                "category",
                "true_category"
            ]
            if c in tickets_df.columns
        ),
        None
    )

    if "status" not in tickets_df.columns:
        tickets_df["status"] = "Open"

    if "priority" not in tickets_df.columns:
        if cat_col:
            tickets_df["priority"] = (
                tickets_df[cat_col]
                .astype(str)
                .str.lower()
                .map(
                    lambda x: "High"
                    if any(k in x for k in ["cancel", "bill"])
                    else "Normal"
                )
            )
        else:
            tickets_df["priority"] = "Normal"

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Tickets", len(tickets_df))

    col2.metric(
        "Open Tickets",
        int((tickets_df["status"].astype(str) == "Open").sum())
    )

    col3.metric(
        "High Priority",
        int((tickets_df["priority"].astype(str) == "High").sum())
    )

    st.divider()

    filtered_tickets = tickets_df.copy()

    if cat_col:
        category_options = ["All"] + sorted(
            filtered_tickets[cat_col]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        category_filter = st.selectbox(
            "Filter by Category",
            category_options
        )

        if category_filter != "All":
            filtered_tickets = filtered_tickets[
                filtered_tickets[cat_col].astype(str) == category_filter
            ]

    st.metric("Matching Tickets", len(filtered_tickets))

    st.dataframe(
        filtered_tickets,
        width="stretch",
        hide_index=True
    )

# 7. Policy Assistant
elif page == "Policy Assistant":

    st.header("Policy Assistant")

    st.write("Ask questions about the available company policies.")

    question = st.text_input(
        "Enter your policy question",
        placeholder="Example: What is the cancellation policy?"
    )

    if st.button("Ask Policy"):

        if question.strip():

            with st.spinner("Finding policy information..."):

                try:
                    answer = copilot.ask_policy_question(question)

                    st.subheader("Policy Answer")
                    st.write(answer)

                except Exception as e:
                    st.error(f"Unable to answer: {e}")

        else:
            st.warning("Please enter a question.")

# 8. Retention Briefs
elif page == "Retention Briefs":

    st.header("Customer Retention Briefs")

    briefs_df = copilot.get_retention_briefs().copy()

    if briefs_df.empty:

        st.warning("No retention briefs found.")

    else:

        # Expand nested brief details into separate columns
        if "brief" in briefs_df.columns:

            for idx, brief in briefs_df["brief"].items():

                if isinstance(brief, dict):

                    for key, value in brief.items():

                        if key not in briefs_df.columns:
                            briefs_df.loc[idx, key] = value

            briefs_df = briefs_df.drop(columns=["brief"])

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Briefs", len(briefs_df))

        if "status" in briefs_df.columns:

            col2.metric(
                "Valid Briefs",
                int((briefs_df["status"] == "valid").sum())
            )

        else:
            col2.metric("Valid Briefs", "Not available")

        if "risk_band" in briefs_df.columns:

            col3.metric(
                "High Risk",
                int((briefs_df["risk_band"] == "High").sum())
            )

        st.divider()
        st.subheader("Retention Recommendations")

        st.dataframe(
            briefs_df,
            width="stretch",
            hide_index=True
        )
