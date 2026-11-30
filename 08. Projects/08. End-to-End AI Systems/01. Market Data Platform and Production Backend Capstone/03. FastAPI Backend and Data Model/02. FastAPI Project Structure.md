
# 92. Capstone Implementation — Backend Architecture in Practice: Structuring a FastAPI Project, Routers, Services, Schemas, Configuration, Lifespan, Error Handling and Clean Architecture

# 1. The Problem With One Giant Python File

Imagine our entire backend inside one file:

```text
main.py

├── FASTAPI

├── API ROUTES

├── MARKET DATA

├── AI MODELS

├── VALIDATION

├── STORAGE

├── CONFIGURATION

├── ERROR HANDLING

└── LOGGING
```

Initially, this may work.

But as the project grows:

- The file becomes enormous.
- Finding code becomes difficult.
- Testing becomes harder.
- Different responsibilities become mixed together.
- Changing one component may affect another component.

We need to organize our code.

---

# 2. What Is Project Structure?

Project structure means organizing files and folders according to their responsibilities.

Imagine:

```text
PROJECT

├── API

├── SERVICES

├── SCHEMAS

├── CONFIGURATION

├── STORAGE

└── TESTS
```

Instead of putting everything inside one file, we separate the code.

---

# 3. What Is a Python Package?

A Python package is a way of organizing Python modules into a structured collection.

Imagine:

```text
PROJECT

└── app

    ├── __init__.py

    ├── main.py

    ├── services

    └── api
```

Python packages allow us to organize and import code from different parts of our project.

The `__init__.py` file is commonly used to identify a package, although modern Python also supports namespace packages without it in certain situations.

---

# 4. What Is a Python Module?

A module is generally a Python file that contains Python code.

For example:

```text
market_service.py
```

This file may contain:

```python
def get_market_data():

    return {
        "asset": "RENDER"
    }
```

The file is a module.

We can import functionality from it into other Python files.

---

# 5. Module vs Package

MODULE:

```text
ONE PYTHON FILE
```

Example:

```text
market_service.py
```

PACKAGE:

```text
A COLLECTION OF ORGANIZED MODULES
```

Example:

```text
services/

├── market_service.py

├── prediction_service.py

└── model_service.py
```

---

# 6. Our Backend Project Structure

We will create:

```text
ai_backend/

├── app/

│   ├── __init__.py

│   ├── main.py

│   ├── api/

│   │   ├── __init__.py

│   │   └── routes/

│   │       ├── __init__.py

│   │       ├── health.py

│   │       └── market.py

│   ├── services/

│   │   ├── __init__.py

│   │   └── market_service.py

│   ├── schemas/

│   │   ├── __init__.py

│   │   └── market.py

│   └── core/

│       ├── __init__.py

│       └── config.py

└── tests/
```

We will understand every folder.

---

# 7. What Is main.py?

`main.py` is commonly used as the entry point of our application.

It may be responsible for:

- Creating the FastAPI application.
- Registering routers.
- Registering middleware.
- Configuring startup and shutdown behavior.

Imagine:

```text
main.py

↓

CREATE APPLICATION

↓

REGISTER ROUTERS

↓

REGISTER MIDDLEWARE

↓

APPLICATION READY
```

It should not contain every business operation.

---

# 8. What Is the API Folder?

The API folder contains code related to API communication.

Imagine:

```text
api/

└── routes/

    ├── health.py

    └── market.py
```

The API layer handles things such as:

- HTTP requests.
- Routes.
- Request parameters.
- Responses.
- Calling services.

---

# 9. What Is a Router?

A router is a component used to organize API routes into groups.

Imagine:

```text
MARKET ROUTES

├── /market-data

├── /market-data/latest

└── /market-data/history
```

Instead of defining all these routes directly in `main.py`, we can organize them in a separate router.

---

# 10. Why Do We Need Routers?

Imagine our API has:

```text
API

├── HEALTH

├── MARKET

├── PREDICTIONS

├── MODELS

├── USERS

└── REPORTS
```

If everything is inside `main.py`, the file becomes difficult to manage.

Instead:

```text
API

├── health.py

├── market.py

├── predictions.py

├── models.py

├── users.py

└── reports.py
```

Each router can manage a group of related endpoints.

---

# 11. Creating a Health Router

Create:

```text
app/api/routes/health.py
```

Code:

```python
from fastapi import APIRouter

router = APIRouter()


@router.get("/health")
def health_check():

    return {
        "status": "healthy"
    }
```

---

# 12. Understanding APIRouter

## STEP 1

```python
from fastapi import APIRouter
```

We import the router functionality.

## STEP 2

```python
router = APIRouter()
```

We create a router.

## STEP 3

```python
@router.get("/health")
```

We define a GET route belonging to this router.

## STEP 4

```python
def health_check():
```

We define the function that handles the request.

## STEP 5

```python
return {
    "status": "healthy"
}
```

We return the response.

This route is not automatically connected to the main application yet.

We must register the router.

---

# 13. What Is Router Registration?

Router registration means connecting a router to the main FastAPI application.

Imagine:

```text
HEALTH ROUTER

↓

MAIN APPLICATION
```

Without registration, the main application does not automatically know about the routes defined inside that separate router.

---

# 14. Registering Our Health Router

Inside:

```text
app/main.py
```

Code:

```python
from fastapi import FastAPI

from app.api.routes.health import router as health_router

app = FastAPI()

app.include_router(health_router)
```

---

# 15. Understanding include_router()

```python
app.include_router(health_router)
```

This connects the router to our FastAPI application.

Conceptually:

```text
MAIN APPLICATION

↓

HEALTH ROUTER

↓

/health
```

Now our main application includes the health endpoint.

---

# 16. What Is a Service Layer?

A service layer contains application logic.

Imagine:

```text
API ROUTE

↓

SERVICE

↓

PROCESS DATA
```

The API route handles communication.

The service performs the actual application operation.

---

# 17. Why Separate API Routes From Services?

Imagine our API route:

```python
@app.get("/market-data")
def market_data():

    # CALL API

    # PROCESS DATA

    # VALIDATE DATA

    # SAVE DATA

    # RETURN RESULT
```

This route is doing too much.

Instead:

```text
API ROUTE

↓

MARKET SERVICE

↓

COLLECT

↓

PROCESS

↓

RETURN
```

We separate responsibilities.

---

# 18. Creating a Market Service

Create:

```text
app/services/market_service.py
```

Code:

```python
def get_market_data():

    return {
        "asset": "RENDER",
        "price": 1.50,
        "timeframe": "4h"
    }
```

This function represents a simple market-data service.

For now, it returns sample data.

Later, this service could communicate with an exchange API, a data provider or our storage layer.

---

# 19. Understanding Our Market Service

```python
def get_market_data():
```

We define the service function.

```python
return {
    "asset": "RENDER",
    "price": 1.50,
    "timeframe": "4h"
}
```

The service provides market data.

The API route does not need to know how the service internally obtains or prepares the information.

---

# 20. Creating a Market Router

Create:

```text
app/api/routes/market.py
```

Code:

```python
from fastapi import APIRouter

from app.services.market_service import get_market_data

router = APIRouter()


@router.get("/market-data")
def market_data():

    return get_market_data()
```

---

# 21. Understanding the Market Router

## STEP 1

```python
from fastapi import APIRouter
```

We import router functionality.

## STEP 2

```python
from app.services.market_service import get_market_data
```

We import the service function.

## STEP 3

```python
router = APIRouter()
```

We create the router.

## STEP 4

```python
@router.get("/market-data")
```

We define the API route.

## STEP 5

```python
def market_data():
```

We define the route handler.

## STEP 6

```python
return get_market_data()
```

The route calls the service.

The service performs its operation and returns the result.

The route returns that result to the API client.

---

# 22. The Relationship Between Route and Service

```text
CLIENT

↓

GET /market-data

↓

MARKET ROUTER

↓

MARKET SERVICE

↓

DATA

↓

RESPONSE
```

The router handles HTTP communication.

The service handles application operations.

---

# 23. Registering the Market Router

Inside:

```text
app/main.py
```

Code:

```python
from fastapi import FastAPI

from app.api.routes.health import router as health_router

from app.api.routes.market import router as market_router

app = FastAPI()

app.include_router(health_router)

app.include_router(market_router)
```

Now our application contains both routers.

---

# 24. What Is a Schema?

A schema defines the expected structure of data.

Imagine:

```text
MARKET DATA

├── ASSET

├── PRICE

└── TIMEFRAME
```

We can define this structure using a Pydantic model.

Schemas help us organize and validate data.

---

# 25. Why Do We Need Schemas?

Imagine:

```text
API

↓

DATA

↓

EXPECTED STRUCTURE
```

Without a defined structure, different components may produce inconsistent data.

For example:

```json
{
  "asset": "RENDER",
  "price": 1.50
}
```

But another component might return:

```json
{
  "coin": "RENDER",
  "current_price": 1.50
}
```

Our application may become inconsistent.

Schemas help define expected data structures.

---

# 26. Creating a Market Schema

Create:

```text
app/schemas/market.py
```

Code:

```python
from pydantic import BaseModel


class MarketData(BaseModel):

    asset: str

    price: float

    timeframe: str
```

---

# 27. Understanding Our Schema

```python
class MarketData(BaseModel):
```

We create a Pydantic model.

```python
asset: str
```

The asset field is a string.

```python
price: float
```

The price field is a floating-point number.

```python
timeframe: str
```

The timeframe field is a string.

This describes the expected structure of market data.

---

# 28. Using the Schema in Our Router

Update:

```text
app/api/routes/market.py
```

Code:

```python
from fastapi import APIRouter

from app.services.market_service import get_market_data

from app.schemas.market import MarketData

router = APIRouter()


@router.get(
    "/market-data",
    response_model=MarketData
)
def market_data():

    return get_market_data()
```

Now we declare the expected response structure.

---

# 29. What Is Configuration?

Configuration contains settings that control how an application operates.

Imagine:

```text
APPLICATION

├── API URL

├── API KEY

├── DATABASE URL

├── ENVIRONMENT

└── LOGGING SETTINGS
```

Instead of scattering settings across our code, we centralize them.

---

# 30. Why Do We Need Configuration?

Imagine:

```python
API_KEY = "SOME_KEY"
```

We might repeat this value throughout multiple files.

This creates problems.

Instead:

```text
CONFIGURATION

↓

CENTRAL SETTINGS

↓

APPLICATION
```

The application can access settings from a central configuration system.

---

# 31. What Is an Environment Variable?

An environment variable is a value provided to a process through its operating environment.

Imagine:

```text
ENVIRONMENT

↓

API_KEY
```

Our application can read that value without hardcoding it directly into the source code.

Environment variables are commonly used for configuration and secrets.

---

# 32. Creating Configuration

Create:

```text
app/core/config.py
```

Code:

```python
import os


class Settings:

    app_name: str = os.getenv(
        "APP_NAME",
        "AI Backend"
    )

    environment: str = os.getenv(
        "ENVIRONMENT",
        "development"
    )


settings = Settings()
```

---

# 33. Understanding Our Configuration

```python
import os
```

We import the operating-system interface.

```python
os.getenv()
```

This reads an environment variable.

For example:

```python
os.getenv(
    "APP_NAME",
    "AI Backend"
)
```

It tries to retrieve:

```text
APP_NAME
```

If that environment variable is not available, it uses:

```text
AI Backend
```

The settings object centralizes these values.

---

# 34. Using Configuration

Inside:

```text
app/main.py
```

We can use:

```python
from fastapi import FastAPI

from app.core.config import settings

app = FastAPI(
    title=settings.app_name
)
```

Now the application name comes from our configuration.

---

# 35. What Is Application Lifespan?

Application lifespan refers to the startup and shutdown period of an application.

Imagine:

```text
APPLICATION

↓

STARTUP

↓

RUNNING

↓

SHUTDOWN
```

Certain resources need to be initialized when the application starts and cleaned up when it shuts down.

Examples:

- Loading a model.
- Initializing a resource.
- Establishing certain connections.
- Preparing application state.
- Releasing resources.

---

# 36. Why Do We Need Lifespan?

Imagine:

```text
AI MODEL

↓

LOAD MODEL
```

We do not want to repeatedly load the model for every request if the intended architecture is to load it once and reuse it.

We may initialize the model during application startup.

Conceptually:

```text
APPLICATION START

↓

LOAD MODEL

↓

APPLICATION RUNS

↓

USE MODEL
```

---

# 37. Lifespan Example

```python
from contextlib import asynccontextmanager

from fastapi import FastAPI


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Application starting")

    yield

    print("Application shutting down")


app = FastAPI(
    lifespan=lifespan
)
```

---

# 38. Understanding Lifespan

```python
@asynccontextmanager
```

This decorator allows us to define an asynchronous context manager.

```python
async def lifespan(app: FastAPI):
```

We define the lifecycle function.

```python
print("Application starting")
```

This represents startup work.

```python
yield
```

The application runs after this point until the shutdown phase begins.

```python
print("Application shutting down")
```

This represents shutdown work.

FastAPI uses this lifespan function for application startup and shutdown handling.

---

# 39. What Is Application State?

Application state is information or resources maintained by the application while it is running.

Imagine:

```text
APPLICATION

↓

LOADED AI MODEL
```

Instead of loading the model for every request, we may maintain a shared model resource within the application lifecycle, depending on our architecture.

Application state can hold such resources.

---

# 40. What Is Error Handling?

Error handling means responding appropriately when an operation fails.

Imagine:

```text
REQUEST

↓

PROCESSING

↓

ERROR
```

Instead of crashing unexpectedly, our application should handle relevant failures.

---

# 41. Why Is Error Handling Important?

Imagine:

```text
MARKET API

↓

NETWORK FAILURE
```

Our service may fail to retrieve market data.

Instead of returning an unexpected response:

```text
APPLICATION CRASH
```

We should handle the failure appropriately.

```text
FAILURE

↓

ERROR HANDLING

↓

CONTROLLED RESPONSE
```

---

# 42. What Is an HTTPException?

FastAPI provides HTTPException for returning HTTP errors from application code.

Imagine:

```text
REQUEST

↓

ERROR

↓

HTTP RESPONSE
```

We can use it to communicate appropriate HTTP status codes and error details.

---

# 43. HTTPException Example

```python
from fastapi import FastAPI, HTTPException

app = FastAPI()


@app.get("/asset")
def get_asset():

    asset_available = False

    if not asset_available:

        raise HTTPException(
            status_code=404,
            detail="Asset not found"
        )

    return {
        "asset": "RENDER"
    }
```

---

# 44. Understanding the Example

```python
asset_available = False
```

We simulate an unavailable asset.

```python
if not asset_available:
```

We check whether the asset is available.

```python
raise HTTPException(
    status_code=404,
    detail="Asset not found"
)
```

We raise an HTTP exception.

FastAPI handles this exception and produces an HTTP error response.

---

# 45. What Is Clean Architecture?

Clean Architecture is a set of architectural ideas that aim to organize software around clearly separated responsibilities and boundaries.

One important principle:

```text
CORE APPLICATION LOGIC

↓

SHOULD NOT BE TIED TOO TIGHTLY

↓

TO EXTERNAL DETAILS
```

Imagine:

```text
API

↓

APPLICATION LOGIC

↓

CORE OPERATIONS
```

The core application operations should ideally be less dependent on specific frameworks, databases or external services.

---

# 46. Understanding Architectural Boundaries

Imagine:

```text
FASTAPI

↓

HTTP COMMUNICATION
```

Then:

```text
SERVICE LAYER

↓

APPLICATION OPERATIONS
```

Then:

```text
DATA ACCESS

↓

DATA STORAGE
```

Each layer has a responsibility.

---

# 47. What Is an Architectural Boundary?

An architectural boundary separates one responsibility or component from another.

Imagine:

```text
API BOUNDARY

↓

SERVICE BOUNDARY

↓

DATA ACCESS BOUNDARY
```

Each component communicates through defined interfaces or contracts.

This helps reduce unnecessary dependency between components.

---

# 48. What Is Coupling?

Coupling describes how strongly components depend on one another.

Imagine:

```text
COMPONENT A

↓

DIRECTLY DEPENDS ON MANY DETAILS

↓

COMPONENT B
```

If Component B changes, Component A may also need to change.

That is an example of tightly coupled components.

---

# 49. What Is Loose Coupling?

Loose coupling means components depend less directly on the internal implementation details of other components.

Imagine:

```text
COMPONENT A

↓

DEFINED INTERFACE

↓

COMPONENT B
```

Component A interacts through a defined contract rather than relying heavily on Component B's internal details.

Loose coupling can make systems easier to modify and test.

---

# 50. What Is High Cohesion?

High cohesion means a component's responsibilities are closely related.

Imagine:

```text
MARKET SERVICE

├── MARKET DATA OPERATIONS

├── MARKET DATA PROCESSING

└── MARKET DATA RELATED LOGIC
```

These responsibilities are closely related.

A highly cohesive component has a focused responsibility.

---

# 51. High Cohesion and Loose Coupling

A good architectural goal is:

```text
HIGH COHESION

+

LOOSE COUPLING
```

Meaning:

```text
COMPONENT

↓

FOCUSED RESPONSIBILITY
```

And:

```text
COMPONENT

↓

LIMITED UNNECESSARY DEPENDENCIES
```

This can help make software easier to maintain.

---

# 52. Our Organized FastAPI Project

```text
ai_backend/

├── app/

│   ├── __init__.py

│   ├── main.py

│   ├── api/

│   │   ├── __init__.py

│   │   └── routes/

│   │       ├── __init__.py

│   │       ├── health.py

│   │       └── market.py

│   ├── services/

│   │   ├── __init__.py

│   │   └── market_service.py

│   ├── schemas/

│   │   ├── __init__.py

│   │   └── market.py

│   └── core/

│       ├── __init__.py

│       └── config.py

└── tests/
```

---

# 53. What Each Folder Does

## app/

Contains the main application code.

## main.py

Creates the FastAPI application and connects components.

## api/

Contains API-related functionality.

## api/routes/

Contains API route definitions organized into groups.

## services/

Contains application operations and business logic.

## schemas/

Contains data models and expected structures.

## core/

Contains central application configuration and other core application concerns.

## tests/

Contains tests for the application.

---

# 54. Complete Request Flow

Imagine a dashboard requests market data.

```text
WEB DASHBOARD

↓

HTTP REQUEST

↓

FASTAPI

↓

MARKET ROUTER

↓

MARKET SERVICE

↓

DATA SOURCE

↓

MARKET SERVICE

↓

MARKET ROUTER

↓

HTTP RESPONSE

↓

WEB DASHBOARD
```

---

# 55. Complete Architecture

```text
                    CLIENT

                      │

                      ▼

                FASTAPI APPLICATION

                      │

             ┌────────┴────────┐

             ▼                 ▼

          ROUTERS          MIDDLEWARE

             │

             ▼

          SERVICES

             │

      ┌──────┼──────┐

      ▼      ▼      ▼

    DATA   MODEL  STORAGE

      │      │      │

      └──────┼──────┘

             ▼

          RESPONSE
```

---

# 56. Final Understanding

PROJECT STRUCTURE:

```text
ORGANIZE CODE INTO RESPONSIBLE COMPONENTS
```

MODULE:

```text
A PYTHON FILE
```

PACKAGE:

```text
A STRUCTURED COLLECTION OF PYTHON MODULES
```

ROUTER:

```text
ORGANIZE API ROUTES
```

SERVICE:

```text
APPLICATION OPERATIONS AND LOGIC
```

SCHEMA:

```text
EXPECTED DATA STRUCTURE
```

CONFIGURATION:

```text
CENTRAL APPLICATION SETTINGS
```

LIFESPAN:

```text
APPLICATION STARTUP AND SHUTDOWN
```

ERROR HANDLING:

```text
HANDLE FAILURES APPROPRIATELY
```

COUPLING:

```text
HOW STRONGLY COMPONENTS DEPEND ON EACH OTHER
```

COHESION:

```text
HOW CLOSELY RELATED A COMPONENT'S RESPONSIBILITIES ARE
```

CLEAN ARCHITECTURE:

```text
ORGANIZE SOFTWARE WITH CLEAR RESPONSIBILITIES AND BOUNDARIES
```

---

# 57. Our Capstone Engineering Journey

```text
AI CAPSTONE

├── ARCHITECTURE

├── DATA COLLECTION

├── API CLIENT

├── DATA VALIDATION

├── STORAGE

├── ORCHESTRATION

├── TESTING

├── SECURITY

├── CI/CD

├── DEPLOYMENT

├── MONITORING

├── DISTRIBUTED SYSTEMS

└── BACKEND ENGINEERING

    ├── FASTAPI

    ├── ROUTERS

    ├── SERVICES

    ├── SCHEMAS

    ├── CONFIGURATION

    ├── LIFESPAN

    ├── ERROR HANDLING

    └── CLEAN ARCHITECTURE
```

NEXT TOPIC:

# 93. Capstone Implementation — API Authentication and Authorization: Authentication vs Authorization, JWT, Access Tokens, Refresh Tokens, Password Security, Roles, Permissions and Secure API Access.
