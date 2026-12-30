from contextlib import closing
import hashlib
from pathlib import Path
import re
import secrets
import sqlite3

import requests
import streamlit as st
import streamlit.components.v1 as components

from utils.db import get_conn
from utils.file_ops import API_URL


_browser_session = components.declare_component(
    "browser_session", path=str(Path(__file__).resolve().parents[1] / "components" / "browser_session")
)
_COOKIE_PREFIX = "ml_insight_session_"
_TAB_PATTERN = re.compile(r"[A-Za-z0-9_-]{32}")


def ensure_session():
    command = st.session_state.get("_auth_command")
    browser = _browser_session(command=command, default=None, key="browser_session")
    if command:
        if browser and browser.get("failed") == command["id"]:
            st.session_state.pop("_auth_command")
            st.session_state["_auth_error"] = browser["error"]
            st.rerun()
        st.stop()
    if browser is None:
        st.stop()

    if error := st.session_state.pop("_auth_error", None):
        st.sidebar.error(error)
    if browser.get("error") and browser.get("failed") is None:
        st.error("Browser session storage is unavailable. Enable it to sign in.")
        st.stop()

    st.session_state["user_id"] = None
    st.session_state.pop("username", None)
    tab = browser.get("tab")
    if not isinstance(tab, str) or not _TAB_PATTERN.fullmatch(tab):
        return

    token = st.context.cookies.get(_COOKIE_PREFIX + tab)
    if not token:
        return

    try:
        response = requests.post(f"{API_URL}/auth/session", json={"tab": tab, "token": token}, timeout=5)
        if response.status_code in (401, 422):
            return
        response.raise_for_status()
    except requests.RequestException:
        st.error("Could not verify the login session. Reload to try again.")
        st.stop()

    session = response.json()
    st.session_state["user_id"] = session["user_id"]
    st.session_state["username"] = session["username"]


def logout():
    st.session_state["_auth_command"] = {"action": "logout", "id": secrets.token_hex(8)}
    st.rerun()


def render_login_ui():
    st.sidebar.header("👤 Account")
    tab_login, tab_register = st.sidebar.tabs(["Login", "Register"])

    with tab_login:
        with st.form("login_form", clear_on_submit=True):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submit = st.form_submit_button("Login")

        if submit:
            try:
                response = requests.post(
                    f"{API_URL}/auth/login", json={"username": username, "password": password}, timeout=5,
                )
                if response.status_code == 401:
                    st.sidebar.error("Invalid username or password.")
                else:
                    response.raise_for_status()
                    st.session_state["_auth_command"] = {
                        "action": "login", "id": secrets.token_hex(8), "grant": response.json()["grant"],
                    }
                    st.rerun()
            except requests.RequestException:
                st.sidebar.error("Could not reach the login service. Please try again.")

    with tab_register:
        with st.form("register_form"):
            new_user = st.text_input("New Username")
            new_pass = st.text_input("New Password", type="password")
            submit_reg = st.form_submit_button("Register")

        if submit_reg:
            try:
                with closing(get_conn()) as conn, conn:
                    conn.execute(
                        "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                        (new_user, hashlib.sha256(new_pass.encode()).hexdigest()),
                    )
            except sqlite3.IntegrityError:
                st.sidebar.error("Username already exists.")
            else:
                st.sidebar.success("Registration successful!")
