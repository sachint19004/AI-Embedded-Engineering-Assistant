from google.adk.agents import LlmAgent

# A tiny, simple agent to test the tool
root_agent = LlmAgent(
    name="TEST_ROBOT",
    model="gemini-flash-latest",
    description="I am a test.",
    instruction="Say hello."
)