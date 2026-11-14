"""Run the preservation contract against the teacher-offload implementation."""
import test_v5_hand_field_preservation as contract
import v5_hand_field_preservation_offload as offload
contract.h=offload

if __name__=='__main__':
    contract.unittest.main(module=contract)
