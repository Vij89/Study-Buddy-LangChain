
import os
from dotenv import load_dotenv


from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import CommaSeparatedListOutputParser
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.prompts import MessagesPlaceholder

# Load API key
load_dotenv()

# Initialize Gemini model
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.3
)

# Create prompt template
prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in one simple sentence as if you are teaching a beginner."
)

# Create LCEL chain
chain = prompt | model

# Invoke chain
response = chain.invoke({"topic": "Quantum Computing"})

# Print response
print("PART 1: BASIC EXPLAINER")
if isinstance(response.content, list):
    for item in response.content:
        if item.get("type") == "text":
            print(item["text"])
else:
    print(response.content)

# PART 2: OUTPUT PARSER

parser = CommaSeparatedListOutputParser()

format_instructions = parser.get_format_instructions()

prompt2 = ChatPromptTemplate.from_template(
    """Explain {topic} in simple language.
    Give exactly three key points.
    {format_instructions}"""
)

chain2 = prompt2 | model | parser

response2 = chain2.invoke({
    "topic": "Machine Learning",
    "format_instructions": format_instructions
})

print("\nPART 2: OUTPUT PARSER")
print(response2)

# PART 3: CONVERSATIONAL MEMORY

memory = ConversationBufferMemory(
    memory_key="conversation_history",
    return_messages=True
)

prompt3 = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful Study Buddy. Remember details shared by the student."),
    MessagesPlaceholder(variable_name="conversation_history"),
    ("human", "{input}")
])

chain3 = prompt3 | model


# Conversation 1
question1 = "My name is Vijay."

history = memory.load_memory_variables({})["conversation_history"]

response3 = chain3.invoke({
    "input": question1,
    "conversation_history": history
})

memory.save_context(
    {"input": question1},
    {"output": response3.content}
)

print("\nPART 3: CONVERSATIONAL MEMORY")
print("Student:", question1)
print("Study Buddy:", response3.content)


# Conversation 2
question2 = "What is my name?"

history = memory.load_memory_variables({})["conversation_history"]

response4 = chain3.invoke({
    "input": question2,
    "conversation_history": history
})

memory.save_context(
    {"input": question2},
    {"output": response4.content}
)

print("Student:", question2)
print("Study Buddy:", response4.content)