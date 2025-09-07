# config.py

from azureml.core import Workspace
from azureml.core.authentication import InteractiveLoginAuthentication

def get_workspace(subscription_id, resource_group, workspace_name, workspace_region):
    try:
        interactive_auth = InteractiveLoginAuthentication(tenant_id="your-tenant-id")
        ws = Workspace(subscription_id=subscription_id,
                       resource_group=resource_group,
                       workspace_name=workspace_name,
                       auth=interactive_auth)
        print("Workspace loaded from existing configuration.")
    except:
        ws = Workspace.create(name=workspace_name,
                             subscription_id=subscription_id,
                             resource_group=resource_group,
                             location=workspace_region,
                             auth=interactive_auth)
        print("Workspace created.")

    # Save the workspace configuration to a file
    ws.write_config()

    return ws
