The purpose of the repository is to listen on GitHub and identify any issue tied to a repository or an enhacement.
(In order to simplify the process, the agent will be polling Github vs. having a webhook tied to github. The main reason is to have this agent to be run locally vs having it on a cloud provider. As it will run locally, to ensure security, the API will not be exposed on the open)
The first action is to reach Github every hour to find out if new incidents have been created or enhancements have been requested. This action is deterministic and does not require AI.
Once a new item has been identified, it is being shared with the agent, then the agent:
- Evaluate the request to understand if there is any malicius request
- Assign the ticket to ensure it is not being worked again
- Clone the repository
- Analyze the request vs. repository to confirm the action is needed
- If not change is needed, it will update the item to done with the comments that no action was performed as the code already covered it
- if change is needed, it will create a plan, evaluate the code, perform the change and run the regression tests
- once code is completed, the agent will push the change to Github on a new branch tied to the ticket and letting the user (HILT) to decide if it merges the change or if it discards it
- update the ticket to completed, adding in the ticket the link to the committed branch.

