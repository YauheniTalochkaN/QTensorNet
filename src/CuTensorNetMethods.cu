#include "CuTensorNetMethods.hh"

namespace QTensorNet
{
    namespace CuTensorNetMethods
    {
        bool MPI_ = false;
        double flopsToStartMPI_ = 1.0E14;
        
        const cudaDataType_t typeData_ = CUDA_C_64F; 
        const cutensornetComputeType_t typeCompute_ = CUTENSORNET_COMPUTE_64F;

        void SetSVDConfig(cutensornetHandle_t handle,
                          cutensornetTensorSVDConfig_t svdConfig,
                          double absCutoff, 
                          double relCutoff, 
                          cutensornetTensorSVDPartition_t partition,
                          cutensornetTensorSVDNormalization_t renorm,
                          cutensornetTensorSVDAlgo_t svdAlgo,
                          const void* svdParams, 
                          size_t svdParamsSize)
        {
            HANDLE_CUTN_ERROR(cutensornetTensorSVDConfigSetAttribute(handle, 
                                                                     svdConfig, 
                                                                     CUTENSORNET_TENSOR_SVD_CONFIG_ABS_CUTOFF, 
                                                                     &absCutoff, 
                                                                     sizeof(absCutoff)));
            
            HANDLE_CUTN_ERROR(cutensornetTensorSVDConfigSetAttribute(handle, 
                                                                     svdConfig, 
                                                                     CUTENSORNET_TENSOR_SVD_CONFIG_REL_CUTOFF, 
                                                                     &relCutoff, 
                                                                     sizeof(relCutoff)));

            HANDLE_CUTN_ERROR(cutensornetTensorSVDConfigSetAttribute(handle, 
                                                                     svdConfig,
                                                                     CUTENSORNET_TENSOR_SVD_CONFIG_S_PARTITION, 
                                                                     &partition, 
                                                                     sizeof(partition)));
            
            HANDLE_CUTN_ERROR(cutensornetTensorSVDConfigSetAttribute(handle, 
                                                                     svdConfig, 
                                                                     CUTENSORNET_TENSOR_SVD_CONFIG_S_NORMALIZATION, 
                                                                     &renorm, 
                                                                     sizeof(renorm)));

            HANDLE_CUTN_ERROR(cutensornetTensorSVDConfigSetAttribute(handle, 
                                                                     svdConfig,
                                                                     CUTENSORNET_TENSOR_SVD_CONFIG_ALGO, 
                                                                     &svdAlgo, 
                                                                     sizeof(svdAlgo)));
            
            if((svdParams != nullptr) && (svdParamsSize > 0))
            {
                HANDLE_CUTN_ERROR(cutensornetTensorSVDConfigSetAttribute(handle, 
                                                                         svdConfig,
                                                                         CUTENSORNET_TENSOR_SVD_CONFIG_ALGO_PARAMS, 
                                                                         svdParams, 
                                                                         svdParamsSize));
            }
        }

        void SetContractionOptimizerAttributes(cutensornetHandle_t handle,
                                               cutensornetContractionOptimizerConfig_t optimizerConfig,
                                               const ContractionOptimizerAttributes& optimizerAttributes)
        {
            for(const auto& [attr, val] : optimizerAttributes)
            {
                switch(attr)
                {
                    case CUTENSORNET_CONTRACTION_OPTIMIZER_CONFIG_GRAPH_ALGORITHM:
                    {
                        auto enumVal = static_cast<cutensornetGraphAlgo_t>(val);

                        HANDLE_CUTN_ERROR(cutensornetContractionOptimizerConfigSetAttribute(handle,
                                                                                            optimizerConfig,
                                                                                            attr,
                                                                                            &enumVal,
                                                                                            sizeof(enumVal)));
                    }
                    break;
                
                    case CUTENSORNET_CONTRACTION_OPTIMIZER_CONFIG_SLICER_MEMORY_MODEL:
                    {
                        auto enumVal = static_cast<cutensornetMemoryModel_t>(val);

                        HANDLE_CUTN_ERROR(cutensornetContractionOptimizerConfigSetAttribute(handle,
                                                                                            optimizerConfig,
                                                                                            attr,
                                                                                            &enumVal,
                                                                                            sizeof(enumVal)));
                    }
                    break;
                
                    case CUTENSORNET_CONTRACTION_OPTIMIZER_CONFIG_COST_FUNCTION_OBJECTIVE:
                    {
                        auto enumVal = static_cast<cutensornetOptimizerCost_t>(val);

                        HANDLE_CUTN_ERROR(cutensornetContractionOptimizerConfigSetAttribute(handle,
                                                                                            optimizerConfig,
                                                                                            attr,
                                                                                            &enumVal,
                                                                                            sizeof(enumVal)));
                    }
                    break;
                
                    case CUTENSORNET_CONTRACTION_OPTIMIZER_CONFIG_SMART_OPTION:
                    {
                        auto enumVal = static_cast<cutensornetSmartOption_t>(val);

                        HANDLE_CUTN_ERROR(cutensornetContractionOptimizerConfigSetAttribute(handle,
                                                                                            optimizerConfig,
                                                                                            attr,
                                                                                            &enumVal,
                                                                                            sizeof(enumVal)));
                    }
                    break;
                
                    default:

                        HANDLE_CUTN_ERROR(cutensornetContractionOptimizerConfigSetAttribute(handle,
                                                                                            optimizerConfig,
                                                                                            attr,
                                                                                            &val,
                                                                                            sizeof(val)));
                    break;
                }
            }
        }

        void ContractTensors(const std::vector<std::vector<int32_t>>& modesIn,
                             const std::vector<std::vector<int64_t>>& extentsIn,
                             const std::vector<cutensornetTensorQualifiers_t>& qualifiersIn,
                             const std::vector<const void*>& tensorsIn,
                             const std::vector<int32_t>& modesOut,
                             size_t dimOut,
                             void* tensorOut,
                             cudaStream_t stream,
                             double memoryFactor,
                             uint64_t workSpaceLimit,
                             const std::vector<cutensornetNodePair_t>& pathData,
                             const cutensornetWorksizePref_t& workSpacePreference,
                             const ContractionOptimizerAttributes& optimizerAttributes,
                             bool mpi)
        {        
            int rank{-1};
            HANDLE_MPI_ERROR(MPI_Comm_rank(MPI_COMM_WORLD, &rank));

            cutensornetHandle_t handle = CuHandle::GetCuTensorNetHandle();

            cutensornetNetworkDescriptor_t descNet;
            HANDLE_CUTN_ERROR(cutensornetCreateNetwork(handle, &descNet));

            size_t numInputTensors = modesIn.size();

            std::vector<int64_t> tensorIDs(numInputTensors);

            for(size_t t = 0; t < numInputTensors; ++t)
            {
                HANDLE_CUTN_ERROR(cutensornetNetworkAppendTensor(handle,
                                                                 descNet,
                                                                 static_cast<int32_t>(modesIn[t].size()),
                                                                 extentsIn[t].data(),
                                                                 modesIn[t].data(),
                                                                 &qualifiersIn[t],
                                                                 typeData_,
                                                                 &tensorIDs[t]));
            }

            HANDLE_CUTN_ERROR(cutensornetNetworkSetOutputTensor(handle,
                                                                descNet,
                                                                static_cast<int32_t>(modesOut.size()),
                                                                (modesOut.size() > 0UL) ? modesOut.data() : nullptr,
                                                                typeData_));


            HANDLE_CUTN_ERROR(cutensornetNetworkSetAttribute(handle,
                                                             descNet,
                                                             CUTENSORNET_NETWORK_COMPUTE_TYPE,
                                                             &typeCompute_,
                                                             sizeof(typeCompute_)));

            size_t freeMem, totalMem;
            HANDLE_CUDA_ERROR(cudaMemGetInfo(&freeMem, &totalMem));
            uint64_t limit = static_cast<uint64_t>(static_cast<double>(freeMem) * memoryFactor);

            if((limit > workSpaceLimit) && (workSpaceLimit > 0UL))
            {
                limit = workSpaceLimit;
            }

            bool mpirun = false;
            MPI_Comm cutnComm = MPI_COMM_NULL;

            if((rank > 0) && mpi && MPI_)
            {
                mpirun = true;

                HANDLE_MPI_ERROR(MPI_Comm_dup(MPI_COMM_WORLD, &cutnComm));
                HANDLE_CUTN_ERROR(cutensornetDistributedResetConfiguration(handle, &cutnComm, sizeof(cutnComm)));
            }

            cutensornetContractionOptimizerInfo_t optimizerInfo;
            cutensornetContractionOptimizerConfig_t optimizerConfig;

            HANDLE_CUTN_ERROR(cutensornetCreateContractionOptimizerInfo(handle, descNet, &optimizerInfo));

            if(pathData.empty())
            {
                HANDLE_CUTN_ERROR(cutensornetCreateContractionOptimizerConfig(handle, &optimizerConfig));
                SetContractionOptimizerAttributes(handle, optimizerConfig, optimizerAttributes);
                
                HANDLE_CUTN_ERROR(cutensornetContractionOptimize(handle, 
                                                                 descNet, 
                                                                 optimizerConfig, 
                                                                 limit, 
                                                                 optimizerInfo));
            }
            else
            {
                cutensornetContractionPath_t customPath;

                customPath.numContractions = static_cast<int32_t>(pathData.size());
                customPath.data = const_cast<cutensornetNodePair_t*>(pathData.data());

                HANDLE_CUTN_ERROR(cutensornetContractionOptimizerInfoSetAttribute(handle, 
                                                                                  optimizerInfo, 
                                                                                  CUTENSORNET_CONTRACTION_OPTIMIZER_INFO_PATH, 
                                                                                  &customPath, 
                                                                                  sizeof(customPath)));

                HANDLE_CUTN_ERROR(cutensornetNetworkSetOptimizerInfo(handle,
                                                                     descNet,
                                                                     optimizerInfo));
            }
            
            if((rank == 0) && mpi && MPI_ && pathData.empty())
            {         
                double flopCount;
                HANDLE_CUTN_ERROR(cutensornetContractionOptimizerInfoGetAttribute(handle,
                                                                                  optimizerInfo,
                                                                                  CUTENSORNET_CONTRACTION_OPTIMIZER_INFO_FLOP_COUNT,
                                                                                  &flopCount,
                                                                                  sizeof(flopCount)));
                
                int64_t sliceNumber;
                HANDLE_CUTN_ERROR(cutensornetContractionOptimizerInfoGetAttribute(handle,
                                                                                  optimizerInfo,
                                                                                  CUTENSORNET_CONTRACTION_OPTIMIZER_INFO_NUM_SLICES,
                                                                                  &sliceNumber,
                                                                                  sizeof(sliceNumber)));
                
                if(flopCount > flopsToStartMPI_)
                {
                    mpirun = true;

                    HANDLE_CUTN_ERROR(cutensornetDestroyContractionOptimizerInfo(optimizerInfo));
                    HANDLE_CUTN_ERROR(cutensornetDestroyContractionOptimizerConfig(optimizerConfig));

                    SendSignalToMPICommWorld(0);

                    SendContractionMetaDataToMPICommWorld(modesIn,
                                                          extentsIn,
                                                          qualifiersIn,
                                                          tensorsIn,
                                                          modesOut, 
                                                          dimOut,
                                                          workSpacePreference,
                                                          optimizerAttributes,
                                                          0);

                    HANDLE_MPI_ERROR(MPI_Comm_dup(MPI_COMM_WORLD, &cutnComm));
                    HANDLE_CUTN_ERROR(cutensornetDistributedResetConfiguration(handle, &cutnComm, sizeof(cutnComm)));

                    HANDLE_CUTN_ERROR(cutensornetCreateContractionOptimizerInfo(handle, descNet, &optimizerInfo));

                    HANDLE_CUTN_ERROR(cutensornetCreateContractionOptimizerConfig(handle, &optimizerConfig));
                    SetContractionOptimizerAttributes(handle, optimizerConfig, optimizerAttributes);

                    HANDLE_CUTN_ERROR(cutensornetContractionOptimize(handle, 
                                                                     descNet, 
                                                                     optimizerConfig, 
                                                                     limit, 
                                                                     optimizerInfo));
                }
            }

            cutensornetWorkspaceDescriptor_t workDesc;
            HANDLE_CUTN_ERROR(cutensornetCreateWorkspaceDescriptor(handle, &workDesc));

            HANDLE_CUTN_ERROR(cutensornetWorkspaceComputeContractionSizes(handle, 
                                                                          descNet, 
                                                                          optimizerInfo, 
                                                                          workDesc));
            
            int64_t worksize_scratch = 0;
            HANDLE_CUTN_ERROR(cutensornetWorkspaceGetMemorySize(handle, 
                                                                workDesc,
                                                                workSpacePreference, 
                                                                CUTENSORNET_MEMSPACE_DEVICE, 
                                                                CUTENSORNET_WORKSPACE_SCRATCH, 
                                                                &worksize_scratch));

            if(worksize_scratch > limit)
            {
                std::cerr << "CuTensorNetMethods::ContractTensors: Warning:"
                             "The required size of scratch exceeds the current workspace limit." << std::endl;
            }

            void *scratch_ptr = nullptr;

            if(worksize_scratch > 0) 
            {
                HANDLE_CUDA_ERROR(cudaMalloc(&scratch_ptr, worksize_scratch));

                HANDLE_CUTN_ERROR(cutensornetWorkspaceSetMemory(handle, 
                                                                workDesc,
                                                                CUTENSORNET_MEMSPACE_DEVICE, 
                                                                CUTENSORNET_WORKSPACE_SCRATCH, 
                                                                scratch_ptr, 
                                                                worksize_scratch));
            }

            HANDLE_CUTN_ERROR(cutensornetNetworkPrepareContraction(handle,
                                                                   descNet,
                                                                   workDesc));

            for(size_t t = 0; t < numInputTensors; ++t)
            {
                HANDLE_CUTN_ERROR(cutensornetNetworkSetInputTensorMemory(handle,
                                                                         descNet,
                                                                         tensorIDs[t],
                                                                         tensorsIn[t],
                                                                         nullptr));
            }

            HANDLE_CUTN_ERROR(cutensornetNetworkSetOutputTensorMemory(handle,
                                                                      descNet,
                                                                      tensorOut,
                                                                      nullptr));

            auto it = std::find_if(optimizerAttributes.begin(), optimizerAttributes.end(), 
                                   [](const auto& pair) {return pair.first == CUTENSORNET_CONTRACTION_OPTIMIZER_CONFIG_SLICER_DISABLE_SLICING;});

            int32_t disableSlicing = 0;

            if(it != optimizerAttributes.end())
            {
                disableSlicing = it->second;
            }
            
            cutensornetSliceGroup_t sliceGroup = nullptr;

            if(disableSlicing == 0)
            {
                int64_t numSlices = 0;

                HANDLE_CUTN_ERROR(cutensornetContractionOptimizerInfoGetAttribute(handle,
                                                                                  optimizerInfo,
                                                                                  CUTENSORNET_CONTRACTION_OPTIMIZER_INFO_NUM_SLICES,
                                                                                  &numSlices,
                                                                                  sizeof(numSlices)));
                
                HANDLE_CUTN_ERROR(cutensornetCreateSliceGroupFromIDRange(handle, 0, numSlices, 1, &sliceGroup));
            }

            HANDLE_CUTN_ERROR(cutensornetNetworkContract(handle,
                                                         descNet,
                                                         0,
                                                         workDesc,
                                                         sliceGroup,
                                                         stream));

            HANDLE_CUDA_ERROR(cudaStreamSynchronize(stream));
            
            HANDLE_CUTN_ERROR(cutensornetDestroySliceGroup(sliceGroup));
            HANDLE_CUTN_ERROR(cutensornetDestroyWorkspaceDescriptor(workDesc));
            HANDLE_CUTN_ERROR(cutensornetDestroyContractionOptimizerInfo(optimizerInfo));
            HANDLE_CUTN_ERROR(cutensornetDestroyNetwork(descNet));
            HANDLE_CUDA_ERROR(cudaFree(scratch_ptr));

            if(pathData.empty())
            {
                HANDLE_CUTN_ERROR(cutensornetDestroyContractionOptimizerConfig(optimizerConfig));
            }

            if(mpirun)
            {
                HANDLE_CUTN_ERROR(cutensornetDistributedResetConfiguration(handle, nullptr, 0));
                HANDLE_MPI_ERROR(MPI_Comm_free(&cutnComm));
            }
        }

        void ApplyTensorSVD(const std::vector<int32_t>& modesInAB,
                            const std::vector<int64_t>& extentsInAB,
                            const std::vector<int32_t>& modesOutA,
                            const std::vector<int64_t>& extentsOutA,
                            const std::vector<int32_t>& modesOutB,
                            const std::vector<int64_t>& extentsOutB,
                            const std::pair<size_t, size_t>& bondIndices,
                            const void* tensorInAB,
                            void* tensorOutA,
                            void* tensorOutB,
                            int64_t& newABbondExtent,
                            cudaStream_t stream,
                            double absCutoff, 
                            double relCutoff, 
                            cutensornetTensorSVDPartition_t partition,
                            cutensornetTensorSVDNormalization_t renorm,
                            cutensornetTensorSVDAlgo_t svdAlgo,
                            const void* svdParams, 
                            size_t svdParamsSize,
                            const cutensornetWorksizePref_t& workSpacePreference,
                            bool verbose)
        {
            cutensornetHandle_t handle = CuHandle::GetCuTensorNetHandle();
            
            cutensornetTensorDescriptor_t descTensorInAB;
            HANDLE_CUTN_ERROR(cutensornetCreateTensorDescriptor(handle,
                                                                static_cast<int32_t>(modesInAB.size()),
                                                                extentsInAB.data(),
                                                                nullptr, 
                                                                modesInAB.data(),
                                                                typeData_,
                                                                &descTensorInAB));
            
            cutensornetTensorDescriptor_t descTensorOutA;
            HANDLE_CUTN_ERROR(cutensornetCreateTensorDescriptor(handle,
                                                                static_cast<int32_t>(modesOutA.size()),
                                                                extentsOutA.data(),
                                                                nullptr, 
                                                                modesOutA.data(),
                                                                typeData_,
                                                                &descTensorOutA));

            cutensornetTensorDescriptor_t descTensorOutB;
            HANDLE_CUTN_ERROR(cutensornetCreateTensorDescriptor(handle,
                                                                static_cast<int32_t>(modesOutB.size()),
                                                                extentsOutB.data(),
                                                                nullptr, 
                                                                modesOutB.data(),
                                                                typeData_,
                                                                &descTensorOutB));

            cutensornetTensorSVDConfig_t svdConfig;
            HANDLE_CUTN_ERROR(cutensornetCreateTensorSVDConfig(handle, &svdConfig));

            SetSVDConfig(handle,
                         svdConfig,
                         absCutoff, 
                         relCutoff, 
                         partition,
                         renorm,
                         svdAlgo,
                         svdParams, 
                         svdParamsSize);

            cutensornetWorkspaceDescriptor_t workDesc;
            HANDLE_CUTN_ERROR(cutensornetCreateWorkspaceDescriptor(handle, &workDesc));

            HANDLE_CUTN_ERROR(cutensornetWorkspaceComputeSVDSizes(handle, 
                                                                  descTensorInAB, 
                                                                  descTensorOutA, 
                                                                  descTensorOutB, 
                                                                  svdConfig,
                                                                  workDesc));

            int64_t device_worksize_scratch = 0;
            int64_t host_worksize_scratch = 0;

            HANDLE_CUTN_ERROR(cutensornetWorkspaceGetMemorySize(handle, 
                                                                workDesc,
                                                                CUTENSORNET_WORKSIZE_PREF_RECOMMENDED, 
                                                                CUTENSORNET_MEMSPACE_DEVICE, 
                                                                CUTENSORNET_WORKSPACE_SCRATCH, 
                                                                &device_worksize_scratch));

            HANDLE_CUTN_ERROR(cutensornetWorkspaceGetMemorySize(handle, 
                                                                workDesc,
                                                                CUTENSORNET_WORKSIZE_PREF_RECOMMENDED, 
                                                                CUTENSORNET_MEMSPACE_HOST, 
                                                                CUTENSORNET_WORKSPACE_SCRATCH, 
                                                                &host_worksize_scratch));

            void *device_scratch_ptr = nullptr;
            void *host_scratch_ptr = nullptr;

            if(device_worksize_scratch > 0) 
            {
                HANDLE_CUDA_ERROR(cudaMalloc(&device_scratch_ptr, device_worksize_scratch));

                HANDLE_CUTN_ERROR(cutensornetWorkspaceSetMemory(handle, 
                                                                workDesc,
                                                                CUTENSORNET_MEMSPACE_DEVICE, 
                                                                CUTENSORNET_WORKSPACE_SCRATCH, 
                                                                device_scratch_ptr, 
                                                                device_worksize_scratch));
            }

            if(host_worksize_scratch > 0) 
            {
                host_scratch_ptr = malloc(host_worksize_scratch);

                HANDLE_CUTN_ERROR(cutensornetWorkspaceSetMemory(handle, 
                                                                workDesc,
                                                                CUTENSORNET_MEMSPACE_HOST, 
                                                                CUTENSORNET_WORKSPACE_SCRATCH, 
                                                                host_scratch_ptr, 
                                                                host_worksize_scratch));
            }

            cutensornetTensorSVDInfo_t svdInfo;
            HANDLE_CUTN_ERROR(cutensornetCreateTensorSVDInfo(handle, &svdInfo));

            HANDLE_CUTN_ERROR(cutensornetTensorSVD(handle, 
                                                   descTensorInAB, tensorInAB, 
                                                   descTensorOutA, tensorOutA,
                                                   nullptr,
                                                   descTensorOutB, tensorOutB, 
                                                   svdConfig, 
                                                   svdInfo,
                                                   workDesc,
                                                   stream));

            HANDLE_CUDA_ERROR(cudaStreamSynchronize(stream));
            
            if(verbose)
            {
                int64_t fullExtent;
                int64_t reducedExtent;
                double discardedWeight;

                HANDLE_CUTN_ERROR(cutensornetTensorSVDInfoGetAttribute(handle, 
                                                                       svdInfo, 
                                                                       CUTENSORNET_TENSOR_SVD_INFO_FULL_EXTENT, 
                                                                       &fullExtent, 
                                                                       sizeof(fullExtent)));
                HANDLE_CUTN_ERROR(cutensornetTensorSVDInfoGetAttribute(handle, 
                                                                       svdInfo, 
                                                                       CUTENSORNET_TENSOR_SVD_INFO_REDUCED_EXTENT, 
                                                                       &reducedExtent, 
                                                                       sizeof(reducedExtent)));
                HANDLE_CUTN_ERROR(cutensornetTensorSVDInfoGetAttribute(handle, 
                                                                       svdInfo, 
                                                                       CUTENSORNET_TENSOR_SVD_INFO_DISCARDED_WEIGHT, 
                                                                       &discardedWeight, 
                                                                       sizeof(discardedWeight)));

                std::cout << "CuTensorNetMethods::ApplyTensorSVD: Virtual bond truncated from " << fullExtent 
                          << " to " << reducedExtent << std::scientific << std::setprecision(5)
                          << " with a discarded weight " << discardedWeight << std::endl << std::defaultfloat;
            }
        
            int32_t numModesA = static_cast<int32_t>(modesOutA.size());
            std::vector<int64_t> extA(numModesA);
            HANDLE_CUTN_ERROR(cutensornetGetTensorDetails(handle, descTensorOutA, &numModesA, nullptr, nullptr, extA.data(), nullptr));

            newABbondExtent = extA.at(bondIndices.first);

            HANDLE_CUTN_ERROR(cutensornetDestroyWorkspaceDescriptor(workDesc));
            HANDLE_CUTN_ERROR(cutensornetDestroyTensorSVDInfo(svdInfo));
            HANDLE_CUTN_ERROR(cutensornetDestroyTensorDescriptor(descTensorInAB));
            HANDLE_CUTN_ERROR(cutensornetDestroyTensorDescriptor(descTensorOutA));
            HANDLE_CUTN_ERROR(cutensornetDestroyTensorDescriptor(descTensorOutB));
            HANDLE_CUTN_ERROR(cutensornetDestroyTensorSVDConfig(svdConfig));
            HANDLE_CUDA_ERROR(cudaFree(device_scratch_ptr));
            free(host_scratch_ptr);
        }

        void ApplyTensorQR(const std::vector<int32_t>& modesInAB,
                           const std::vector<int64_t>& extentsInAB,
                           const std::vector<int32_t>& modesOutA,
                           const std::vector<int64_t>& extentsOutA,
                           const std::vector<int32_t>& modesOutB,
                           const std::vector<int64_t>& extentsOutB,
                           const void* tensorInAB,
                           void* tensorOutA,
                           void* tensorOutB,
                           cudaStream_t stream)
        {
            cutensornetHandle_t handle = CuHandle::GetCuTensorNetHandle();
            
            cutensornetTensorDescriptor_t descTensorInAB;
            HANDLE_CUTN_ERROR(cutensornetCreateTensorDescriptor(handle,
                                                                static_cast<int32_t>(modesInAB.size()),
                                                                extentsInAB.data(),
                                                                nullptr, 
                                                                modesInAB.data(),
                                                                typeData_,
                                                                &descTensorInAB));
            
            cutensornetTensorDescriptor_t descTensorOutA;
            HANDLE_CUTN_ERROR(cutensornetCreateTensorDescriptor(handle,
                                                                static_cast<int32_t>(modesOutA.size()),
                                                                extentsOutA.data(),
                                                                nullptr, 
                                                                modesOutA.data(),
                                                                typeData_,
                                                                &descTensorOutA));

            cutensornetTensorDescriptor_t descTensorOutB;
            HANDLE_CUTN_ERROR(cutensornetCreateTensorDescriptor(handle,
                                                                static_cast<int32_t>(modesOutB.size()),
                                                                extentsOutB.data(),
                                                                nullptr, 
                                                                modesOutB.data(),
                                                                typeData_,
                                                                &descTensorOutB));

            cutensornetWorkspaceDescriptor_t workDesc;
            HANDLE_CUTN_ERROR(cutensornetCreateWorkspaceDescriptor(handle, &workDesc));

            HANDLE_CUTN_ERROR(cutensornetWorkspaceComputeQRSizes(handle, 
                                                                  descTensorInAB, 
                                                                  descTensorOutA, 
                                                                  descTensorOutB, 
                                                                  workDesc));

            int64_t device_worksize_scratch = 0;
            int64_t host_worksize_scratch = 0;

            HANDLE_CUTN_ERROR(cutensornetWorkspaceGetMemorySize(handle, 
                                                                workDesc,
                                                                CUTENSORNET_WORKSIZE_PREF_RECOMMENDED, 
                                                                CUTENSORNET_MEMSPACE_DEVICE, 
                                                                CUTENSORNET_WORKSPACE_SCRATCH, 
                                                                &device_worksize_scratch));

            HANDLE_CUTN_ERROR(cutensornetWorkspaceGetMemorySize(handle, 
                                                                workDesc,
                                                                CUTENSORNET_WORKSIZE_PREF_RECOMMENDED, 
                                                                CUTENSORNET_MEMSPACE_HOST, 
                                                                CUTENSORNET_WORKSPACE_SCRATCH, 
                                                                &host_worksize_scratch));

            void *device_scratch_ptr = nullptr;
            void *host_scratch_ptr = nullptr;

            if(device_worksize_scratch > 0) 
            {
                HANDLE_CUDA_ERROR(cudaMalloc(&device_scratch_ptr, device_worksize_scratch));

                HANDLE_CUTN_ERROR(cutensornetWorkspaceSetMemory(handle, 
                                                                workDesc,
                                                                CUTENSORNET_MEMSPACE_DEVICE, 
                                                                CUTENSORNET_WORKSPACE_SCRATCH, 
                                                                device_scratch_ptr, 
                                                                device_worksize_scratch));
            }

            if(host_worksize_scratch > 0) 
            {
                host_scratch_ptr = malloc(host_worksize_scratch);

                HANDLE_CUTN_ERROR(cutensornetWorkspaceSetMemory(handle, 
                                                                workDesc,
                                                                CUTENSORNET_MEMSPACE_HOST, 
                                                                CUTENSORNET_WORKSPACE_SCRATCH, 
                                                                host_scratch_ptr, 
                                                                host_worksize_scratch));
            }

            HANDLE_CUTN_ERROR(cutensornetTensorQR(handle, 
                                                  descTensorInAB, tensorInAB, 
                                                  descTensorOutA, tensorOutA,
                                                  descTensorOutB, tensorOutB, 
                                                  workDesc,
                                                  stream));

            HANDLE_CUDA_ERROR(cudaStreamSynchronize(stream));

            HANDLE_CUTN_ERROR(cutensornetDestroyWorkspaceDescriptor(workDesc));
            HANDLE_CUTN_ERROR(cutensornetDestroyTensorDescriptor(descTensorInAB));
            HANDLE_CUTN_ERROR(cutensornetDestroyTensorDescriptor(descTensorOutA));
            HANDLE_CUTN_ERROR(cutensornetDestroyTensorDescriptor(descTensorOutB));
            HANDLE_CUDA_ERROR(cudaFree(device_scratch_ptr));
            free(host_scratch_ptr);
        }

        void MPI_Bcast_Tensor(void* data, uint64_t totalBytes, int root, MPI_Comm comm)
        {
            constexpr uint64_t CHUNK_SIZE = 1ULL << 28;
        
            auto* ptr = static_cast<std::byte*>(data);
        
            uint64_t offset = 0;
        
            while(offset < totalBytes)
            {
                const uint64_t remaining = totalBytes - offset;
            
                const int chunk = static_cast<int>(std::min(remaining, CHUNK_SIZE));
            
                HANDLE_MPI_ERROR(MPI_Bcast(ptr + offset, chunk, MPI_BYTE, root, comm));
            
                offset += chunk;
            }
        }

        void SendContractionMetaDataToMPICommWorld(const std::vector<std::vector<int32_t>>& modesIn,
                                                   const std::vector<std::vector<int64_t>>& extentsIn,
                                                   const std::vector<cutensornetTensorQualifiers_t>& qualifiersIn,
                                                   const std::vector<const void*>& tensorsIn,
                                                   const std::vector<int32_t>& modesOut,
                                                   size_t dimOut,
                                                   const cutensornetWorksizePref_t& workSpacePreference,
                                                   const ContractionOptimizerAttributes& optimizerAttributes,
                                                   int32_t numAutotuningIterations)
        {
            if(!MPI_) return;

            int rank{-1};
            HANDLE_MPI_ERROR(MPI_Comm_rank(MPI_COMM_WORLD, &rank));

            if(rank != 0)
            {
                throw std::runtime_error("CuTensorNetMethods::SendContractionMetaDataToMPICommWorld: "
                                         "The method can be only executed by the main process (rank == 0).");
            }

            size_t numInputTensors = modesIn.size();
            HANDLE_MPI_ERROR(MPI_Bcast((void*)(&numInputTensors), 1, MPI_UINT64_T, 0, MPI_COMM_WORLD));

            for(size_t i = 0; i < numInputTensors; ++i) 
            {
                size_t numModes = modesIn[i].size();
                HANDLE_MPI_ERROR(MPI_Bcast((void*)(&numModes), 1, MPI_UINT64_T, 0, MPI_COMM_WORLD));

                HANDLE_MPI_ERROR(MPI_Bcast((void*)(modesIn[i].data()), numModes, MPI_INT32_T, 0, MPI_COMM_WORLD));
                HANDLE_MPI_ERROR(MPI_Bcast((void*)(extentsIn[i].data()), numModes, MPI_INT64_T, 0, MPI_COMM_WORLD));
                HANDLE_MPI_ERROR(MPI_Bcast((void*)(&qualifiersIn[i]), sizeof(cutensornetTensorQualifiers_t), MPI_BYTE, 0, MPI_COMM_WORLD));

                bool isNullPtr = tensorsIn[i] == nullptr;
                HANDLE_MPI_ERROR(MPI_Bcast((void*)(&isNullPtr), 1, MPI_CXX_BOOL, 0, MPI_COMM_WORLD));
                
                if(!isNullPtr)
                {
                    int64_t dim = std::accumulate(extentsIn[i].begin(),
                                                  extentsIn[i].end(),
                                                  1L,
                                                  [](int64_t acc, const int64_t& current) {return acc * current;});

                    MPI_Bcast_Tensor(const_cast<void*>(tensorsIn[i]), dim * sizeof(complexType), 0, MPI_COMM_WORLD);
                }
            }

            size_t numModesOut = modesOut.size();
            HANDLE_MPI_ERROR(MPI_Bcast((void*)(&numModesOut), 1, MPI_UINT64_T, 0, MPI_COMM_WORLD));

            if(numModesOut > 0UL)
            {
                HANDLE_MPI_ERROR(MPI_Bcast((void*)(modesOut.data()), numModesOut, MPI_INT32_T, 0, MPI_COMM_WORLD));
                HANDLE_MPI_ERROR(MPI_Bcast((void*)(&dimOut), 1, MPI_UINT64_T, 0, MPI_COMM_WORLD));
            }

            HANDLE_MPI_ERROR(MPI_Bcast((void*)(&workSpacePreference), sizeof(cutensornetWorksizePref_t), MPI_BYTE, 0, MPI_COMM_WORLD));

            size_t numAttributes = optimizerAttributes.size();
            HANDLE_MPI_ERROR(MPI_Bcast((void*)(&numAttributes), 1, MPI_UINT64_T, 0, MPI_COMM_WORLD));

            for(auto& [attr, val] : optimizerAttributes)
            {
                HANDLE_MPI_ERROR(MPI_Bcast((void*)(&attr), sizeof(cutensornetContractionOptimizerConfigAttributes_t), MPI_BYTE, 0, MPI_COMM_WORLD));
                HANDLE_MPI_ERROR(MPI_Bcast((void*)(&val), 1, MPI_INT32_T, 0, MPI_COMM_WORLD));
            }

            HANDLE_MPI_ERROR(MPI_Bcast((void*)(&numAutotuningIterations), 1, MPI_INT32_T, 0, MPI_COMM_WORLD));
        }

        void ReceiveContractionMetaDataFromMPICommWorld(std::vector<std::vector<int32_t>>& modesIn,
                                                        std::vector<std::vector<int64_t>>& extentsIn,
                                                        std::vector<cutensornetTensorQualifiers_t>& qualifiersIn,
                                                        std::vector<void*>& tensorsIn,
                                                        std::vector<int32_t>& modesOut,
                                                        size_t& dimOut,
                                                        cutensornetWorksizePref_t& workSpacePreference,
                                                        ContractionOptimizerAttributes& optimizerAttributes,
                                                        int32_t& numAutotuningIterations)
        {       
            if(!MPI_) return;

            int rank{-1};
            HANDLE_MPI_ERROR(MPI_Comm_rank(MPI_COMM_WORLD, &rank));

            if(rank == 0)
            {
                throw std::runtime_error("CuTensorNetMethods::ReceiveContractionMetaDataFromMPICommWorld: "
                                         "The method must be executed by the secondary processes (rank != 0).");
            }

            size_t numInputTensors;
            HANDLE_MPI_ERROR(MPI_Bcast((void*)(&numInputTensors), 1, MPI_UINT64_T, 0, MPI_COMM_WORLD));

            modesIn.resize(numInputTensors);
            extentsIn.resize(numInputTensors);
            qualifiersIn.resize(numInputTensors);
            tensorsIn.resize(numInputTensors);

            for(size_t i = 0; i < numInputTensors; ++i) 
            {
                size_t numModes;
                HANDLE_MPI_ERROR(MPI_Bcast((void*)(&numModes), 1, MPI_UINT64_T, 0, MPI_COMM_WORLD));

                modesIn[i].resize(numModes);
                extentsIn[i].resize(numModes);

                HANDLE_MPI_ERROR(MPI_Bcast((void*)(modesIn[i].data()), numModes, MPI_INT32_T, 0, MPI_COMM_WORLD));
                HANDLE_MPI_ERROR(MPI_Bcast((void*)(extentsIn[i].data()), numModes, MPI_INT64_T, 0, MPI_COMM_WORLD));
                HANDLE_MPI_ERROR(MPI_Bcast((void*)(&qualifiersIn[i]), sizeof(cutensornetTensorQualifiers_t), MPI_BYTE, 0, MPI_COMM_WORLD));

                bool isNullPtr;
                HANDLE_MPI_ERROR(MPI_Bcast((void*)(&isNullPtr), 1, MPI_CXX_BOOL, 0, MPI_COMM_WORLD));
                
                if(!isNullPtr)
                {
                    int64_t dim = std::accumulate(extentsIn[i].begin(),
                                                  extentsIn[i].end(),
                                                  1L,
                                                  [](int64_t acc, const int64_t& current) {return acc * current;});
                    
                    HANDLE_CUDA_ERROR(cudaMalloc(&tensorsIn[i], static_cast<size_t>(dim) * sizeof(complexType)));

                    MPI_Bcast_Tensor(tensorsIn[i], dim * sizeof(complexType), 0, MPI_COMM_WORLD);
                }
            }

            size_t numModesOut;
            HANDLE_MPI_ERROR(MPI_Bcast((void*)(&numModesOut), 1, MPI_UINT64_T, 0, MPI_COMM_WORLD));

            modesOut.resize(numModesOut);

            if(numModesOut > 0UL)
            {
                HANDLE_MPI_ERROR(MPI_Bcast((void*)(modesOut.data()), numModesOut, MPI_INT32_T, 0, MPI_COMM_WORLD));
                HANDLE_MPI_ERROR(MPI_Bcast((void*)(&dimOut), 1, MPI_UINT64_T, 0, MPI_COMM_WORLD));
            }
            else
            {
                dimOut = 1UL;
            }

            HANDLE_MPI_ERROR(MPI_Bcast((void*)(&workSpacePreference), sizeof(cutensornetWorksizePref_t), MPI_BYTE, 0, MPI_COMM_WORLD));

            size_t numAttributes;
            HANDLE_MPI_ERROR(MPI_Bcast((void*)(&numAttributes), 1, MPI_UINT64_T, 0, MPI_COMM_WORLD));

            optimizerAttributes.resize(numAttributes);

            for(auto& [attr, val] : optimizerAttributes)
            {
                HANDLE_MPI_ERROR(MPI_Bcast((void*)(&attr), sizeof(cutensornetContractionOptimizerConfigAttributes_t), MPI_BYTE, 0, MPI_COMM_WORLD));
                HANDLE_MPI_ERROR(MPI_Bcast((void*)(&val), 1, MPI_INT32_T, 0, MPI_COMM_WORLD));
            }

            HANDLE_MPI_ERROR(MPI_Bcast((void*)(&numAutotuningIterations), 1, MPI_INT32_T, 0, MPI_COMM_WORLD));
        }

        void SendSignalToMPICommWorld(int32_t key) 
        {       
            if(!MPI_) return;

            int rank{-1};
            HANDLE_MPI_ERROR(MPI_Comm_rank(MPI_COMM_WORLD, &rank));

            if(rank != 0)
            {
                throw std::runtime_error("CuTensorNetMethods::SendSignalToMPICommWorld: "
                                         "The method can be only executed by the main process (rank == 0).");
            }

            HANDLE_MPI_ERROR(MPI_Bcast((void*)(&key), 1, MPI_INT32_T, 0, MPI_COMM_WORLD));
        }

        void MPIContractionHelper()
        {
            if(!MPI_) return;

            int rank{-1};
            HANDLE_MPI_ERROR(MPI_Comm_rank(MPI_COMM_WORLD, &rank));

            if(rank == 0)
            {
                throw std::runtime_error("CuTensorNetMethods::MPIContractionHelper: "
                                         "The method must be executed by the secondary processes (rank != 0).");
            }

            while(true)
            {
                int key;
                HANDLE_MPI_ERROR(MPI_Bcast((void*)(&key), 1, MPI_INT32_T, 0, MPI_COMM_WORLD));

                if((key != 0) && (key != 1)) break;

                cudaStream_t stream;
                HANDLE_CUDA_ERROR(cudaStreamCreate(&stream));

                std::vector<std::vector<int32_t>> modesIn;
                std::vector<std::vector<int64_t>> extentsIn;
                std::vector<cutensornetTensorQualifiers_t> qualifiersIn;
                std::vector<void*> tensorsIn;
                std::vector<int32_t> modesOut;
                size_t dimOut;
                cutensornetWorksizePref_t workSpacePreference;
                ContractionOptimizerAttributes optimizerAttributes;
                int32_t numAutotuningIterations;

                ReceiveContractionMetaDataFromMPICommWorld(modesIn,
                                                           extentsIn,
                                                           qualifiersIn,
                                                           tensorsIn,
                                                           modesOut,
                                                           dimOut,
                                                           workSpacePreference,
                                                           optimizerAttributes,
                                                           numAutotuningIterations);

                std::vector<const void*> const_tensorsIn(tensorsIn.begin(), tensorsIn.end());

                void* tensorOut;
                HANDLE_CUDA_ERROR(cudaMalloc(&tensorOut, dimOut * sizeof(complexType)));

                if(key == 0)
                {                    
                    ContractTensors(modesIn,
                                    extentsIn,
                                    qualifiersIn,
                                    const_tensorsIn,
                                    modesOut,
                                    dimOut,
                                    tensorOut,
                                    stream,
                                    0.8,
                                    0UL,
                                    {},
                                    workSpacePreference,
                                    optimizerAttributes,
                                    true);
                }
                else if(key == 1)
                {                                                                               
                    TensorNetDescriptor opTNDesc(modesIn, 
                                                 extentsIn, 
                                                 qualifiersIn, 
                                                 modesOut, 
                                                 dimOut);
                    
                    OperatorVectorProduct* opMatVecProduct = BuildOperatorVectorProduct(opTNDesc,
                                                                                        const_tensorsIn,
                                                                                        stream,
                                                                                        0.8,
                                                                                        0UL,
                                                                                        workSpacePreference,
                                                                                        optimizerAttributes,
                                                                                        numAutotuningIterations,
                                                                                        true);

                    void* tensorIn;
                    HANDLE_CUDA_ERROR(cudaMalloc(&tensorIn, opMatVecProduct->GetInTensorSize() * sizeof(complexType)));

                    while(true)
                    {
                        bool start;
                        HANDLE_MPI_ERROR(MPI_Bcast((void*)(&start), 1, MPI_CXX_BOOL, 0, MPI_COMM_WORLD));

                        if(!start) break;
                        
                        opMatVecProduct->GetProductFunction()(tensorIn, tensorOut);
                    }

                    HANDLE_CUDA_ERROR(cudaFree(tensorIn));
                                                                                    
                    opMatVecProduct->ClearTNMetaData();

                    delete opMatVecProduct;
                }

                for(auto ten : tensorsIn)
                {
                    HANDLE_CUDA_ERROR(cudaFree(ten));
                }

                HANDLE_CUDA_ERROR(cudaFree(tensorOut));
                HANDLE_CUDA_ERROR(cudaStreamDestroy(stream));
            }
        }

        OperatorVectorProduct* BuildOperatorVectorProduct(const TensorNetDescriptor& rOmegaTNDesc,
                                                          const std::vector<const void*>& rOmegaInTensors,
                                                          cudaStream_t stream,
                                                          double memoryFactor,
                                                          uint64_t workSpaceLimit,
                                                          const cutensornetWorksizePref_t& workSpacePreference,
                                                          const CuTensorNetMethods::ContractionOptimizerAttributes& optimizerAttributes,
                                                          int32_t numAutotuningIterations,
                                                          bool mpi)
        {
            int rank{-1};
            HANDLE_MPI_ERROR(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
            
            const auto& rOmegaInModes = rOmegaTNDesc.GetInModes();
            const auto& rOmegaInExtents = rOmegaTNDesc.GetInExtents();
            const auto& rOmegaInQualifiers = rOmegaTNDesc.GetInQualifiers();
            const auto& rOmegaOutModes = rOmegaTNDesc.GetOutModes();
            
            size_t dimOut = rOmegaTNDesc.GetOutTensorSize();
            size_t numInputTensors = rOmegaInModes.size();

            cutensornetHandle_t handle = CuHandle::GetCuTensorNetHandle();
            
            cutensornetNetworkDescriptor_t descNet;
            HANDLE_CUTN_ERROR(cutensornetCreateNetwork(handle, &descNet));

            std::vector<int64_t> tensorIDs(numInputTensors);

            for(size_t t = 0; t < numInputTensors; ++t)
            {
                HANDLE_CUTN_ERROR(cutensornetNetworkAppendTensor(handle,
                                                                 descNet,
                                                                 static_cast<int32_t>(rOmegaInModes[t].size()),
                                                                 rOmegaInExtents[t].data(),
                                                                 rOmegaInModes[t].data(),
                                                                 &rOmegaInQualifiers[t],
                                                                 CuTensorNetMethods::typeData_,
                                                                 &tensorIDs[t]));
            }

            HANDLE_CUTN_ERROR(cutensornetNetworkSetOutputTensor(handle,
                                                                descNet,
                                                                static_cast<int32_t>(rOmegaOutModes.size()),
                                                                rOmegaOutModes.data(),
                                                                CuTensorNetMethods::typeData_));
            
            
            HANDLE_CUTN_ERROR(cutensornetNetworkSetAttribute(handle,
                                                             descNet,
                                                             CUTENSORNET_NETWORK_COMPUTE_TYPE,
                                                             &CuTensorNetMethods::typeCompute_,
                                                             sizeof(CuTensorNetMethods::typeCompute_)));

            size_t freeMem, totalMem;
            HANDLE_CUDA_ERROR(cudaMemGetInfo(&freeMem, &totalMem));
            uint64_t limit = static_cast<uint64_t>(static_cast<double>(freeMem) * memoryFactor);

            if((limit > workSpaceLimit) && (workSpaceLimit > 0UL))
            {
                limit = workSpaceLimit;
            }

            bool mpirun = false;
            MPI_Comm cutnComm = MPI_COMM_NULL;

            if((rank > 0) && mpi && MPI_)
            {
                mpirun = true;

                HANDLE_MPI_ERROR(MPI_Comm_dup(MPI_COMM_WORLD, &cutnComm));
                HANDLE_CUTN_ERROR(cutensornetDistributedResetConfiguration(handle, &cutnComm, sizeof(cutnComm)));
            }

            cutensornetContractionOptimizerInfo_t optimizerInfo;
            cutensornetContractionOptimizerConfig_t optimizerConfig;

            HANDLE_CUTN_ERROR(cutensornetCreateContractionOptimizerInfo(handle, descNet, &optimizerInfo));

            HANDLE_CUTN_ERROR(cutensornetCreateContractionOptimizerConfig(handle, &optimizerConfig));
            SetContractionOptimizerAttributes(handle, optimizerConfig, optimizerAttributes);

            HANDLE_CUTN_ERROR(cutensornetContractionOptimize(handle, 
                                                             descNet, 
                                                             optimizerConfig, 
                                                             limit, 
                                                             optimizerInfo));

            if((rank == 0) && mpi && MPI_)
            {         
                double flopCount;
                HANDLE_CUTN_ERROR(cutensornetContractionOptimizerInfoGetAttribute(handle,
                                                                                  optimizerInfo,
                                                                                  CUTENSORNET_CONTRACTION_OPTIMIZER_INFO_FLOP_COUNT,
                                                                                  &flopCount,
                                                                                  sizeof(flopCount)));
                
                if(flopCount > flopsToStartMPI_)
                {
                    mpirun = true;

                    HANDLE_CUTN_ERROR(cutensornetDestroyContractionOptimizerInfo(optimizerInfo));
                    HANDLE_CUTN_ERROR(cutensornetDestroyContractionOptimizerConfig(optimizerConfig));

                    SendSignalToMPICommWorld(1);

                    SendContractionMetaDataToMPICommWorld(rOmegaInModes,
                                                          rOmegaInExtents,
                                                          rOmegaInQualifiers,
                                                          rOmegaInTensors,
                                                          rOmegaOutModes, 
                                                          dimOut,
                                                          workSpacePreference,
                                                          optimizerAttributes,
                                                          numAutotuningIterations);

                    HANDLE_MPI_ERROR(MPI_Comm_dup(MPI_COMM_WORLD, &cutnComm));
                    HANDLE_CUTN_ERROR(cutensornetDistributedResetConfiguration(handle, &cutnComm, sizeof(cutnComm)));

                    HANDLE_CUTN_ERROR(cutensornetCreateContractionOptimizerInfo(handle, descNet, &optimizerInfo));

                    HANDLE_CUTN_ERROR(cutensornetCreateContractionOptimizerConfig(handle, &optimizerConfig));
                    SetContractionOptimizerAttributes(handle, optimizerConfig, optimizerAttributes);

                    HANDLE_CUTN_ERROR(cutensornetContractionOptimize(handle, 
                                                                     descNet, 
                                                                     optimizerConfig, 
                                                                     limit, 
                                                                     optimizerInfo));
                }
            }
            
            cutensornetWorkspaceDescriptor_t workDesc;
            HANDLE_CUTN_ERROR(cutensornetCreateWorkspaceDescriptor(handle, &workDesc));
            
            HANDLE_CUTN_ERROR(cutensornetWorkspaceComputeContractionSizes(handle, 
                                                                          descNet, 
                                                                          optimizerInfo, 
                                                                          workDesc));
            
            int64_t worksize_scratch = 0;
            
            HANDLE_CUTN_ERROR(cutensornetWorkspaceGetMemorySize(handle, 
                                                                workDesc,
                                                                workSpacePreference, 
                                                                CUTENSORNET_MEMSPACE_DEVICE, 
                                                                CUTENSORNET_WORKSPACE_SCRATCH, 
                                                                &worksize_scratch));
            
            if(worksize_scratch > limit)
            {
                std::cerr << "CuTensorNetMethods::BuildOperatorVectorProduct: Warning:"
                             "The required size of scratch exceeds the current workspace limit." << std::endl;
            }

            void *scratch_ptr = nullptr;

            if(worksize_scratch > 0) 
            {
                HANDLE_CUDA_ERROR(cudaMalloc(&scratch_ptr, worksize_scratch));
            
                HANDLE_CUTN_ERROR(cutensornetWorkspaceSetMemory(handle, 
                                                                workDesc,
                                                                CUTENSORNET_MEMSPACE_DEVICE, 
                                                                CUTENSORNET_WORKSPACE_SCRATCH, 
                                                                scratch_ptr, 
                                                                worksize_scratch));
            }

            HANDLE_CUTN_ERROR(cutensornetNetworkPrepareContraction(handle,
                                                                   descNet,
                                                                   workDesc));

            for(size_t t = 0; t < numInputTensors - 1UL; ++t)
            {
                HANDLE_CUTN_ERROR(cutensornetNetworkSetInputTensorMemory(handle,
                                                                         descNet,
                                                                         tensorIDs[t],
                                                                         rOmegaInTensors[t],
                                                                         nullptr));
            }

            cutensornetNetworkAutotunePreference_t autotunePref;
            HANDLE_CUTN_ERROR(cutensornetCreateNetworkAutotunePreference(handle, &autotunePref));

            HANDLE_CUTN_ERROR(cutensornetNetworkAutotunePreferenceSetAttribute(handle,
                                                                               autotunePref,
                                                                               CUTENSORNET_NETWORK_AUTOTUNE_MAX_ITERATIONS,
                                                                               &numAutotuningIterations,
                                                                               sizeof(numAutotuningIterations)));

            auto it = std::find_if(optimizerAttributes.begin(), optimizerAttributes.end(), 
                                   [](const auto& pair) {return pair.first == CUTENSORNET_CONTRACTION_OPTIMIZER_CONFIG_SLICER_DISABLE_SLICING;});

            int32_t disableSlicing = 0;

            if(it != optimizerAttributes.end())
            {
                disableSlicing = it->second;
            }

            cutensornetSliceGroup_t sliceGroup = nullptr;
            
            if(disableSlicing == 0)
            {
                int64_t numSlices = 0;

                HANDLE_CUTN_ERROR(cutensornetContractionOptimizerInfoGetAttribute(handle,
                                                                                  optimizerInfo,
                                                                                  CUTENSORNET_CONTRACTION_OPTIMIZER_INFO_NUM_SLICES,
                                                                                  &numSlices,
                                                                                  sizeof(numSlices)));
                
                HANDLE_CUTN_ERROR(cutensornetCreateSliceGroupFromIDRange(handle, 0, numSlices, 1, &sliceGroup));
            }

            size_t dimIn = static_cast<size_t>(std::accumulate(rOmegaInExtents.back().begin(),
                                                               rOmegaInExtents.back().end(),
                                                               1L,
                                                               [](int64_t acc, const int64_t& current) {return acc * current;}));

            return new OperatorVectorProduct(handle, 
                                             stream,
                                             cutnComm, 
                                             descNet, 
                                             tensorIDs.back(), 
                                             optimizerConfig,
                                             optimizerInfo,
                                             workDesc, 
                                             scratch_ptr, 
                                             autotunePref, 
                                             sliceGroup,
                                             dimIn,
                                             dimOut,
                                             mpirun);
        }
    }
}