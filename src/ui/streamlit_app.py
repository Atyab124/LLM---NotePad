"""
Streamlit UI for Hallucination Delay Framework

Provides an interactive chat interface with live logging and system monitoring.
"""

import streamlit as st
import sys
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config_loader import load_config, create_orchestrator_config, setup_logging
from src.orchestrator import HallucinationOrchestrator

# Page configuration
st.set_page_config(
    page_title="Hallucination Delay Framework",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    """
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .status-good {
        color: #28a745;
        font-weight: bold;
    }
    .status-warning {
        color: #ffc107;
        font-weight: bold;
    }
    .status-danger {
        color: #dc3545;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .log-entry {
        font-family: monospace;
        font-size: 0.85rem;
        padding: 0.25rem;
        border-left: 3px solid #1f77b4;
        margin: 0.25rem 0;
    }
    .log-warning {
        border-left-color: #ffc107;
        background-color: #fff3cd;
    }
    .log-error {
        border-left-color: #dc3545;
        background-color: #f8d7da;
    }
</style>
""",
    unsafe_allow_html=True,
)


def initialize_session_state():
    """Initialize Streamlit session state"""
    if "initialized" not in st.session_state:
        # Load configuration
        config = load_config()
        setup_logging(config.logging)

        # Create orchestrator
        orch_config = create_orchestrator_config(config)
        orchestrator = HallucinationOrchestrator(orch_config)

        # Store in session state
        st.session_state.config = config
        st.session_state.orchestrator = orchestrator
        st.session_state.messages = []
        st.session_state.logs = []
        st.session_state.detection_history = []
        st.session_state.initialized = True
        st.session_state.show_diagnostics = True
        st.session_state.auto_scroll = True


def add_log(message: str, level: str = "INFO", data: Dict[str, Any] = None):
    """Add a log entry to the session state"""
    log_entry = {
        "timestamp": datetime.now(),
        "level": level,
        "message": message,
        "data": data or {},
    }
    st.session_state.logs.append(log_entry)

    # Keep only last 100 logs
    if len(st.session_state.logs) > 100:
        st.session_state.logs = st.session_state.logs[-100:]


def render_sidebar():
    """Render sidebar with controls and statistics"""
    st.sidebar.markdown("## ⚙️ Configuration")

    orchestrator = st.session_state.orchestrator
    status = orchestrator.get_system_status()

    # Session info
    st.sidebar.markdown("### 📊 Session Stats")
    st.sidebar.metric("Total Turns", status["session"]["total_turns"])
    st.sidebar.metric("Restarts", status["session"]["restart_count"])
    st.sidebar.metric(
        "Restart Limit",
        f"{status['session']['restart_count']}/{status['session']['max_restarts']}",
    )

    # Notepad stats
    notepad_stats = status["notepad"]
    st.sidebar.markdown("### 📝 Context Notepad")
    st.sidebar.metric("Entries", notepad_stats["total_entries"])
    st.sidebar.metric(
        "Token Usage",
        f"{notepad_stats['total_tokens']}/{notepad_stats['context_limit']}",
    )
    if notepad_stats["total_tokens"] > 0:
        utilization = notepad_stats["utilization"] * 100
        st.sidebar.progress(notepad_stats["utilization"])
        st.sidebar.caption(f"Utilization: {utilization:.1f}%")

    # Detector stats
    detector_stats = status["detector"]
    st.sidebar.markdown("### 🔍 Detection Stats")
    st.sidebar.metric("Checks", detector_stats["detection_count"])
    st.sidebar.metric("Alerts", detector_stats["alert_count"])
    if detector_stats["detection_count"] > 0:
        alert_rate = detector_stats["alert_rate"] * 100
        st.sidebar.metric("Alert Rate", f"{alert_rate:.1f}%")

    # Controls
    st.sidebar.markdown("### 🎛️ Controls")

    col1, col2 = st.sidebar.columns(2)
    with col1:
        if st.button("🔄 Reset", use_container_width=True):
            orchestrator.reset()
            st.session_state.messages = []
            st.session_state.logs = []
            st.session_state.detection_history = []
            add_log("System reset", "INFO")
            st.rerun()

    with col2:
        if st.button("📋 Export Logs", use_container_width=True):
            export_logs()

    # Manual Flash Controls
    st.sidebar.markdown("### ⚡ Flash Controls")
    colm1, colm2 = st.sidebar.columns(2)
    with colm1:
        if st.button("📝 Summarize now", use_container_width=True):
            ok = orchestrator.manual_summarize()
            if ok:
                add_log("Manual summarize executed", "INFO")
                st.success("Manual summarize complete")
            else:
                st.info("No turns available to summarize")
    with colm2:
        if st.button("🗜️ Resummarize now", use_container_width=True):
            compact = orchestrator.manual_resummarize()
            add_log("Manual resummarize executed", "INFO", {"compact_preview": compact[:120]})
            st.success("Manual resummarize complete")

    # Display options
    st.sidebar.markdown("### 🎨 Display Options")
    st.session_state.show_diagnostics = st.sidebar.checkbox(
        "Show Diagnostics", value=True
    )
    st.session_state.auto_scroll = st.sidebar.checkbox("Auto-scroll Logs", value=True)

    # Model info
    st.sidebar.markdown("### 🤖 Models")
    st.sidebar.text(f"Main: {st.session_state.config.main.model}")
    st.sidebar.text(f"Flash: {st.session_state.config.flash.model}")
    st.sidebar.text(f"Provider: {st.session_state.config.main.provider}")


def export_logs():
    """Export logs to JSON file"""
    logs_data = {
        "session_start": st.session_state.orchestrator.session_start.isoformat(),
        "messages": st.session_state.messages,
        "logs": [
            {
                "timestamp": log["timestamp"].isoformat(),
                "level": log["level"],
                "message": log["message"],
                "data": log["data"],
            }
            for log in st.session_state.logs
        ],
        "detections": st.session_state.detection_history,
        "final_status": st.session_state.orchestrator.get_system_status(),
    }

    filename = f"hallucination_delay_logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

    st.sidebar.download_button(
        label="💾 Download",
        data=json.dumps(logs_data, indent=2),
        file_name=filename,
        mime="application/json",
    )


def render_chat():
    """Render chat interface"""
    st.markdown('<div class="main-header">💬 Chat</div>', unsafe_allow_html=True)

    # Display chat messages
    for message in st.session_state.messages:
        role = message["role"]
        content = message["content"]

        with st.chat_message(role):
            st.markdown(content)

            # Show metadata if available
            if st.session_state.show_diagnostics and "metadata" in message:
                with st.expander("📊 Metadata"):
                    st.json(message["metadata"])

    # Chat input
    if user_input := st.chat_input("Type your message..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": user_input})

        # Display user message
        with st.chat_message("user"):
            st.markdown(user_input)

        # Generate response
        with st.chat_message("assistant"):
            orchestrator = st.session_state.orchestrator

            # Stream response via orchestrator so turns and intervals are tracked centrally
            response_gen, _ = orchestrator.process_user_message(
                user_input, stream=True
            )
            placeholder = st.empty()
            full_response = ""
            try:
                for chunk in response_gen:
                    full_response += chunk
                    placeholder.markdown(full_response)
            except Exception as e:
                st.error(f"Error while streaming response: {e}")

            # Run post-processing (flash + detector) after streaming completes
            detection_result = orchestrator.post_process_turn()

            # Add to messages
            metadata = {
                "timestamp": datetime.now().isoformat(),
                "turn": orchestrator.total_turns,
            }

            if detection_result:
                metadata["detection"] = detection_result.to_dict()
                st.session_state.detection_history.append(
                    {
                        "turn": orchestrator.total_turns,
                        "timestamp": datetime.now().isoformat(),
                        "result": detection_result.to_dict(),
                    }
                )

                # Show detection alert
                if detection_result.is_hallucinating:
                    st.warning(
                        f"⚠️ Hallucination detected: {detection_result.reason}",
                        icon="🚨",
                    )
                    add_log(
                        "Hallucination detected, context refresh initiated",
                        "WARNING",
                        detection_result.to_dict(),
                    )

            st.session_state.messages.append(
                {"role": "assistant", "content": full_response, "metadata": metadata}
            )

            add_log(f"User turn {orchestrator.total_turns}", "INFO")

        if st.session_state.auto_scroll:
            st.rerun()


def render_logs():
    """Render live log panel"""
    st.markdown("### 📜 Live Logs")

    # Log level filter
    log_levels = ["ALL", "DEBUG", "INFO", "WARNING", "ERROR"]
    selected_level = st.selectbox("Log Level", log_levels, index=2)

    # Filter logs
    filtered_logs = st.session_state.logs
    if selected_level != "ALL":
        filtered_logs = [log for log in filtered_logs if log["level"] == selected_level]

    # Display logs
    log_container = st.container()

    with log_container:
        if not filtered_logs:
            st.info("No logs to display")
        else:
            # Show most recent first
            for log in reversed(filtered_logs[-50:]):  # Last 50 logs
                level = log["level"]
                timestamp = log["timestamp"].strftime("%H:%M:%S")
                message = log["message"]

                # Determine CSS class
                css_class = "log-entry"
                if level in ["WARNING", "WARN"]:
                    css_class += " log-warning"
                elif level in ["ERROR", "CRITICAL"]:
                    css_class += " log-error"

                # Format log entry
                log_html = f'<div class="{css_class}">[{timestamp}] {level}: {message}</div>'
                st.markdown(log_html, unsafe_allow_html=True)

                # Show data if diagnostics enabled
                if st.session_state.show_diagnostics and log["data"]:
                    with st.expander("Details"):
                        st.json(log["data"])


def render_system_status():
    """Render system status and diagnostics"""
    st.markdown("### 🔍 System Diagnostics")

    orchestrator = st.session_state.orchestrator
    status = orchestrator.get_system_status()

    # Create tabs for different views
    tab1, tab2, tab3 = st.tabs(["Overview", "Detection History", "Notepad"])

    with tab1:
        # Overall health
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Chat Turns", status["chat"]["total_turns"])
        with col2:
            st.metric("Flash Summaries", status["notepad"]["total_entries"])
        with col3:
            st.metric("Detections Run", status["detector"]["detection_count"])
        with col4:
            alert_count = status["detector"]["alert_count"]
            status_class = "status-good" if alert_count == 0 else "status-warning"
            st.markdown(
                f'<div class="{status_class}">Alerts: {alert_count}</div>',
                unsafe_allow_html=True,
            )

        # Full status JSON
        with st.expander("📋 Full Status JSON"):
            st.json(status)

    with tab2:
        # Detection history
        if st.session_state.detection_history:
            st.markdown(f"**Total Detections:** {len(st.session_state.detection_history)}")

            for i, detection in enumerate(reversed(st.session_state.detection_history[-10:])):
                result = detection["result"]
                timestamp = detection["timestamp"]
                turn = detection["turn"]

                status_emoji = "🚨" if result["is_hallucinating"] else "✅"
                st.markdown(f"{status_emoji} **Turn {turn}** - {timestamp}")

                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Score", f"{result['score']:.3f}")
                with col2:
                    st.metric("Confidence", f"{result['confidence']:.3f}")

                st.caption(f"Reason: {result['reason']}")

                with st.expander("Diagnostics"):
                    st.json(result["diagnostics"])

                st.divider()
        else:
            st.info("No detections run yet")

    with tab3:
        # Notepad entries
        notepad = orchestrator.notepad
        if len(notepad) > 0:
            st.markdown(f"**Total Entries:** {len(notepad.entries)}")

            for entry in reversed(notepad.entries[-10:]):  # Last 10 entries
                st.markdown(f"**{entry.id}** - {entry.timestamp.strftime('%H:%M:%S')}")
                st.markdown(f"*Turns {entry.turn_range[0]}-{entry.turn_range[1]}*")
                st.text_area(
                    "Summary",
                    entry.summary_text,
                    height=100,
                    key=f"notepad_{entry.id}",
                    disabled=True,
                )
                st.caption(f"Tokens: ~{entry.approx_tokens}")
                st.divider()
        else:
            st.info("Notepad is empty")


def main():
    """Main app entry point"""
    # Initialize
    initialize_session_state()

    # Header
    st.markdown(
        """
    <div style="text-align: center; padding: 1rem 0;">
        <h1>🧠 Hallucination Delay Framework</h1>
        <p style="color: #666;">Real-time LLM hallucination detection with automatic context refresh</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Render sidebar
    render_sidebar()

    # Main layout
    col1, col2 = st.columns([2, 1])

    with col1:
        # Chat interface
        render_chat()

    with col2:
        # Logs and diagnostics
        render_logs()
        st.divider()
        render_system_status()


if __name__ == "__main__":
    main()

