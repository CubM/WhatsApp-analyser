import streamlit as st
import pandas as pd
import plotly.express as px
from collections import defaultdict
from datetime import datetime
import math
from textblob import TextBlob
from pyvis.network import Network
import streamlit.components.v1 as components
import tempfile


def clean_text(text):
    return text.replace("~ ", "").replace("\u200e", "")


@st.cache_data
def load_and_process_data(file_content, word_threshold, is_24_hour_format, group_by):
    word_count = defaultdict(int)
    message_count = defaultdict(int)
    activity_count = defaultdict(int)

    swear_count = defaultdict(int)
    gif_count = defaultdict(int)
    doc_count = defaultdict(int)
    media_count = defaultdict(int)
    sticker_count = defaultdict(int)
    link_count = defaultdict(int)

    heatmap_data = defaultdict(int)
    network_data = defaultdict(lambda: defaultdict(int))

    user_sentiment_sum = defaultdict(float)
    user_sentiment_count = defaultdict(int)
    period_sentiment_sum = defaultdict(float)
    period_sentiment_count = defaultdict(int)

    swear_words = {'fuck', 'shit', 'bitch', 'ass', 'damn', 'crap', 'cunt', 'dick', 'pussy', 'bastard', 'fucking',
                   'bullshit'}

    time_format = "%d/%m/%Y, %H:%M:%S" if is_24_hour_format else "%d/%m/%Y, %I:%M:%S %p"
    lines = file_content.decode("utf-8").splitlines()

    messages_data = []

    last_sender = None
    last_timestamp = None

    for line in lines:
        line = clean_text(line)
        if '] ' in line and ': ' in line:
            try:
                timestamp_str, rest = line.split('] ', 1)
                sender, message = rest.split(': ', 1)
                timestamp = datetime.strptime(timestamp_str[1:], time_format)

                message_count[sender] += 1
                msg_lower = message.lower()

                is_media = False
                if "<media omitted>" in msg_lower or "omitted" in msg_lower or "attached" in msg_lower:
                    is_media = True
                    if "gif" in msg_lower:
                        gif_count[sender] += 1
                    elif "sticker" in msg_lower:
                        sticker_count[sender] += 1
                    elif "document" in msg_lower or "file attached" in msg_lower:
                        doc_count[sender] += 1
                    else:
                        media_count[sender] += 1

                if "http://" in msg_lower or "https://" in msg_lower:
                    link_count[sender] += 1

                words_clean = [w.strip('.,!?"\'()[]*') for w in msg_lower.split()]
                swear_count[sender] += sum(1 for w in words_clean if w in swear_words)

                word_len = 0
                if not is_media:
                    word_len = len(message.split())
                    if word_len <= word_threshold:
                        word_count[sender] += word_len

                if group_by == "day":
                    period_key = timestamp.strftime("%Y-%m-%d")
                elif group_by == "week":
                    period_key = timestamp.strftime("%Y-W%U")
                else:
                    period_key = timestamp.strftime("%Y-%m")

                activity_count[period_key] += 1

                day_of_week = timestamp.strftime('%A')
                hour_of_day = timestamp.hour
                heatmap_data[(day_of_week, hour_of_day)] += 1

                polarity = 0
                if not is_media and word_len > 1:
                    polarity = TextBlob(message).sentiment.polarity
                    user_sentiment_sum[sender] += polarity
                    user_sentiment_count[sender] += 1
                    period_sentiment_sum[period_key] += polarity
                    period_sentiment_count[period_key] += 1

                if last_sender and last_sender != sender:
                    time_diff = (timestamp - last_timestamp).total_seconds()
                    if time_diff < 7200:
                        network_data[last_sender][sender] += 1

                last_sender = sender
                last_timestamp = timestamp

                messages_data.append({
                    "Timestamp": timestamp,
                    "Sender": sender,
                    "WordCount": word_len,
                    "Sentiment": polarity,
                    "Period": period_key
                })

            except ValueError:
                continue

    total_messages = sum(message_count.values())
    total_words = sum(word_count.values())

    stats_data = []
    users = list(message_count.keys())
    for sender in users:
        msgs = message_count[sender]
        words = word_count[sender]
        avg_sent = round(user_sentiment_sum[sender] / user_sentiment_count[sender], 2) if user_sentiment_count[
                                                                                              sender] > 0 else 0

        stats_data.append({
            "Sender": sender,
            "Messages": msgs,
            "Msg %": round((msgs / total_messages) * 100, 2) if total_messages else 0,
            "Words": words,
            "Word %": round((words / total_words) * 100, 2) if total_words else 0,
            "Words/msg": round(words / msgs, 2) if msgs else 0,
            "Avg Sentiment": avg_sent,
            "Swears": swear_count[sender],
            "GIFs": gif_count[sender],
            "Docs": doc_count[sender],
            "Media": media_count[sender],
            "Stickers": sticker_count[sender],
            "Links": link_count[sender]
        })
    df_stats = pd.DataFrame(stats_data)

    activity_data = []
    for period in activity_count.keys():
        avg_sent = period_sentiment_sum[period] / period_sentiment_count[period] if period_sentiment_count[
                                                                                        period] > 0 else 0
        activity_data.append({
            "Period": period,
            "Total Messages": activity_count[period],
            "Avg Sentiment": avg_sent
        })

    df_activity = pd.DataFrame(activity_data)
    if not df_activity.empty:
        df_activity = df_activity.sort_values("Period")

    df_messages = pd.DataFrame(messages_data)

    days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    df_heatmap = pd.DataFrame(index=days_order, columns=range(24)).fillna(0)
    for (day, hour), count in heatmap_data.items():
        if day in df_heatmap.index:
            df_heatmap.at[day, hour] = count

    df_network = pd.DataFrame(index=users, columns=users).fillna(0)
    for replied_to, repliers in network_data.items():
        for replier, count in repliers.items():
            if replied_to in df_network.index and replier in df_network.columns:
                df_network.at[replied_to, replier] = count

    return df_stats, df_activity, df_messages, df_heatmap, df_network


def calculate_engagement_score(df_messages, target_user, alpha=1.5, beta=5.0, start_score=100.0):
    if df_messages.empty:
        return pd.DataFrame()

    start_date = df_messages['Timestamp'].min().replace(hour=0, minute=0, second=0)
    end_date = df_messages['Timestamp'].max()

    user_msgs = df_messages[df_messages['Sender'] == target_user].copy()

    all_days = pd.date_range(start=start_date, end=end_date, freq='D')
    daily_df = pd.DataFrame({'Timestamp': all_days, 'Sender': 'SYSTEM_TICK', 'WordCount': 0})

    combined = pd.concat([user_msgs, daily_df]).sort_values('Timestamp')

    timeline = []
    current_score = start_score
    last_time = start_date

    for _, row in combined.iterrows():
        t = row['Timestamp']
        sender = row['Sender']
        words = row['WordCount']

        delta_mins = (t - last_time).total_seconds() / 60.0

        if delta_mins > 0:
            decay = alpha * math.log1p(delta_mins)
            current_score = max(0, current_score - decay)

        if sender == target_user and words > 0:
            bump = beta * math.log1p(words)
            current_score += bump

        timeline.append({'Timestamp': t, 'Score': current_score})
        last_time = t

    return pd.DataFrame(timeline)


# --- Streamlit UI ---
st.set_page_config(page_title="Interactive Chat Analytics", layout="wide")
st.title("📊 Interactive Chat Analytics")

st.sidebar.header("Configuration")
uploaded_file = st.sidebar.file_uploader("Upload chat.txt", type=["txt"])

is_24_hour_format = st.sidebar.checkbox("24-Hour Time Format", value=True)
word_threshold = st.sidebar.number_input("Word Count Threshold", min_value=1, value=100)
group_by = st.sidebar.selectbox("Group activity by:", options=["day", "week", "month"], index=1)
top_nodes_limit = st.sidebar.number_input("Max Nodes in Network Graph (Top by Words)", min_value=2, value=50)

if uploaded_file is not None:
    file_content = uploaded_file.read()
    df_stats, df_activity, df_messages, df_heatmap, df_network = load_and_process_data(file_content, word_threshold,
                                                                                       is_24_hour_format, group_by)

    if not df_stats.empty:
        user_list = df_stats["Sender"].tolist()

        st.subheader("Leaderboard & Overall Stats")
        st.dataframe(df_stats, use_container_width=True, hide_index=True)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("24/7 Activity Heatmap")
            if not df_heatmap.empty:
                fig_heat = px.imshow(
                    df_heatmap,
                    labels=dict(x="Hour of Day", y="Day of Week", color="Messages"),
                    x=df_heatmap.columns,
                    y=df_heatmap.index,
                    color_continuous_scale="Plasma",
                    aspect="auto"
                )
                fig_heat.update_xaxes(tickmode='linear', tick0=0, dtick=1)
                st.plotly_chart(fig_heat, use_container_width=True)

        with col2:
            st.subheader("Interactive Conversational Network")
            st.markdown(
                f"Displaying top {top_nodes_limit} users. **Nodes are draggable!** Arrows point to the person being responded to. Thicker arrows act as tighter springs pulling users together.")
            if not df_network.empty:
                top_senders_by_words = df_stats.sort_values(by="Words", ascending=False).head(top_nodes_limit)[
                    "Sender"].tolist()

                network_filter = st.selectbox("Isolate Connections for:", ["All Top Users"] + top_senders_by_words)

                net = Network(height='500px', width='100%', directed=True, bgcolor='#ffffff', font_color='black')

                if network_filter != "All Top Users":
                    connected_nodes = set([network_filter])
                    for replied_to in df_network.index:
                        for replier in df_network.columns:
                            weight = int(df_network.at[replied_to, replier])
                            if weight > 0:
                                if replier == network_filter:
                                    connected_nodes.add(replied_to)
                                elif replied_to == network_filter:
                                    connected_nodes.add(replier)
                    nodes_to_display = [n for n in top_senders_by_words if n in connected_nodes]
                else:
                    nodes_to_display = top_senders_by_words

                for node in nodes_to_display:
                    msgs = int(df_stats[df_stats["Sender"] == node]["Messages"].values[0]) if node in df_stats[
                        "Sender"].values else 1
                    node_size = float(math.log1p(msgs) * 5 + 10)

                    node_color = "#FF4500" if node == network_filter else "#4169E1"

                    net.add_node(node, label=node, title=f"{node}: {msgs} msgs", size=node_size, color=node_color)

                edges_added = 0
                for replied_to in df_network.index:
                    if replied_to not in nodes_to_display:
                        continue
                    for replier in df_network.columns:
                        if replier not in nodes_to_display:
                            continue

                        if network_filter != "All Top Users" and replier != network_filter and replied_to != network_filter:
                            continue

                        weight = int(df_network.at[replied_to, replier])
                        if weight > 0:
                            net.add_edge(replier, replied_to, value=weight,
                                         title=f"{replier} replied to {replied_to} {weight} times", color="#A9A9A9")
                            edges_added += 1

                if edges_added > 0:
                    net.set_options("""
                    var options = {
                      "physics": {
                        "barnesHut": {
                          "gravitationalConstant": -3000,
                          "centralGravity": 0.3,
                          "springLength": 150,
                          "springConstant": 0.05,
                          "damping": 0.09,
                          "avoidOverlap": 0.1
                        }
                      },
                      "edges": {
                        "smooth": {
                          "type": "dynamic",
                          "roundness": 0.5
                        }
                      }
                    }
                    """)

                    with tempfile.NamedTemporaryFile(delete=False, suffix='.html') as tmp:
                        net.write_html(tmp.name)
                        tmp.seek(0)
                        html_data = tmp.read().decode('utf-8')

                    components.html(html_data, height=515)
                else:
                    st.info("No network data available for the selected parameters.")

        st.subheader(f"Group Activity Over Time ({group_by.capitalize()})")
        if not df_activity.empty:
            fig_activity = px.line(
                df_activity,
                x="Period",
                y="Total Messages",
                markers=True,
                title=f"Total Messages Sent per {group_by.capitalize()}"
            )
            fig_activity.update_traces(line_shape='spline')
            fig_activity.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig_activity, use_container_width=True)

        st.subheader("Sentiment Analysis Over Time")
        sentiment_target = st.selectbox("Select Target for Sentiment:", ["Overall Group Average"] + user_list)

        if sentiment_target == "Overall Group Average":
            plot_data = df_activity.copy()
            y_col = "Avg Sentiment"
            title_text = "Group Average Sentiment Over Time"
        else:
            user_msgs = df_messages[(df_messages['Sender'] == sentiment_target) & (df_messages['Sentiment'] != 0)]
            plot_data = user_msgs.groupby('Period')['Sentiment'].mean().reset_index()
            y_col = "Sentiment"
            title_text = f"Sentiment Over Time: {sentiment_target}"

        if not plot_data.empty:
            fig_sentiment = px.line(
                plot_data,
                x="Period",
                y=y_col,
                markers=True,
                title=title_text
            )
            fig_sentiment.update_traces(line_shape='spline', line_color='green')
            fig_sentiment.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig_sentiment, use_container_width=True)
        else:
            st.info("Not enough textual data to plot sentiment for this selection.")

        st.subheader("Personal Engagement Score Timeline")
        st.markdown(
            "Score starts at 100, drops logarithmically over time, and bumps up logarithmically based on word count when a message is sent.")

        selected_user_eng = st.selectbox("Select User for Engagement:", options=user_list, key="engagement_user")

        df_score = calculate_engagement_score(df_messages, selected_user_eng)

        if not df_score.empty:
            fig_score = px.line(
                df_score,
                x="Timestamp",
                y="Score",
                title=f"Engagement Activity Score: {selected_user_eng}"
            )
            st.plotly_chart(fig_score, width='stretch')

    else:
        st.warning("No valid data could be parsed. Please check the time format and file contents.")
else:
    st.info("👈 Please upload a chat text file in the sidebar to begin.")