(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                        Version 2025-10-11-13-19-0000                       *
 ******************************************************************************
 *                                   License                                  *
 *============================================================================*
 *                                                                            *
 * It is dual-licensed under the terms of the AGPL 3.0 license and            *
 * a commercial license for proprietary use. See the license.txt file in the  *
 * project root for details.                                                  *
 *                                                                            *
 ******************************************************************************
 *                               AGPL 3.0 license                             *
 *============================================================================*
 *                                                                            *
 * PasLLM - A LLM interference engine                                         *
 * Copyright (C) 2025-2025, Benjamin Rosseaux (benjamin@rosseaux.com)         *
 *                                                                            *
 *  This program is free software: you can redistribute it and/or modify      *
 *  it under the terms of the GNU Affero General Public License as published  *
 *  by the Free Software Foundation, either version 3 of the License, or      *
 *  (at your option) any later version.                                       *
 *                                                                            *
 *  This program is distributed in the hope that it will be useful,           *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of            *
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             *
 *  GNU Affero General Public License for more details.                       *
 *                                                                            *
 *  You should have received a copy of the GNU Affero General Public License  *
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.    *
 *                                                                            *
 ******************************************************************************
 *                              Commercial license                            *
 *============================================================================*
 *                                                                            *
 * Contact the author (benjamin@rosseaux.com) for details, as it is custom    *
 * for every use case.                                                        *
 *                                                                            *
 ******************************************************************************
 *                  General guidelines for code contributors                  *
 *============================================================================*
 *                                                                            *
 * 1. Make sure you are legally allowed to make a contribution under the same *
 *    license(s).                                                             *
 * 2. The license headers goes at the top of each source file, with           *
 *    appropriate copyright notice.                                           *
 * 3. After a pull request, check the status of your pull request on          *
      http://github.com/BeRo1985/PasLLM                                       *
 * 4. Write code, which is compatible with Delphi >=11.2 and FreePascal       *
 *    >= 3.3.1                                                                *
 * 5. Don't use Delphi-only, FreePascal-only or Lazarus-only libraries/units, *
 *    but if needed, make it out-ifdef-able.                                  *
 * 6. No use of third-party libraries/units as possible, but if needed, make  *
 *    it out-ifdef-able.                                                      *
 * 7. Try to use const when possible.                                         *
 * 8. Make sure to comment out writeln, used while debugging.                 *
 * 9. Make sure the code compiles on 32-bit and 64-bit platforms (x86-32,     *
 *    x86-64, ARM, ARM64, etc.).                                              *
 * 10. Make sure the code runs on platforms with weak and strong memory       *
 *     models without any issues.                                             *
 *                                                                            *
 ******************************************************************************)
unit PasLLM.Application;
{$i PasLLM.inc}

interface

uses SysUtils,Classes,PasMP,PasLLM,PasLLM.Backend;

// Backend selection and layer placement for an application inference session.
type { TPasLLMApplicationOptions }
     TPasLLMApplicationOptions=record
      Backend:TPasLLMUTF8String;
      CPUCores:TPasLLMUTF8String;
      CPUActivations:TPasLLMUTF8String;
      DeviceLayers:TPasLLMUTF8String;
      LanguagePlacement,ExpertCacheMiB,DenseCacheMiB,VisionProjector:TPasLLMUTF8String;
      VulkanDevice:TPasLLMUTF8String;
      class function FromEnvironment:TPasLLMApplicationOptions; static;
      function AcquireWorkerPool(out aOwnedPool:TPasMP):TPasMP;
      procedure Apply(const aInstance:TPasLLM);
     end;

function PasLLMModelSourceExists(const aPath:TPasLLMUTF8String):boolean;
function PasLLMResolveModelSource(const aDirectory,aName:TPasLLMUTF8String):TPasLLMUTF8String;
function PasLLMModelSources(const aDirectory:TPasLLMUTF8String):TPasLLMUTF8StringDynamicArray;

implementation

uses PasLLM.Loader.SafeTensors;

{ TPasLLMApplicationOptions }

class function TPasLLMApplicationOptions.FromEnvironment:TPasLLMApplicationOptions;
begin
 result.Backend:=GetEnvironmentVariable('PASLLM_BACKEND');
 result.CPUCores:=GetEnvironmentVariable('PASLLM_CPU_CORES');
 result.CPUActivations:=GetEnvironmentVariable('PASLLM_CPU_ACTIVATIONS');
 result.DeviceLayers:=GetEnvironmentVariable('PASLLM_DEVICE_LAYERS');
 result.LanguagePlacement:=GetEnvironmentVariable('PASLLM_LANGUAGE_PLACEMENT');
 result.ExpertCacheMiB:=GetEnvironmentVariable('PASLLM_EXPERT_CACHE_MIB');
 result.DenseCacheMiB:=GetEnvironmentVariable('PASLLM_DENSE_CACHE_MIB');
 result.VisionProjector:=GetEnvironmentVariable('PASLLM_MMPROJ');
 result.VulkanDevice:=GetEnvironmentVariable('PASLLM_VULKAN_DEVICE');
end;

{$ifdef linux}
type TPasLLMCPUSet=array of TPasLLMPtrUInt;

function sched_getaffinity(aThread:TPasLLMInt32;aSize:TPasLLMSizeUInt;aSet:pointer):TPasLLMInt32; cdecl; external 'c';
function sched_setaffinity(aThread:TPasLLMInt32;aSize:TPasLLMSizeUInt;aSet:pointer):TPasLLMInt32; cdecl; external 'c';

// Sysfs attributes expose a single line and need not report its actual length.
function ReadCPUAttribute(const aPath:string):string;
var Attribute:TextFile;
begin
 AssignFile(Attribute,'/sys/devices/system/cpu/'+aPath);
 Reset(Attribute);
 try
  ReadLn(Attribute,result);
 finally
  CloseFile(Attribute);
 end;
end;

function CreatePhysicalCorePool:TPasMP;
const BitsPerWord=SizeOf(TPasLLMPtrUInt)*8;
var Allowed,Selected:TPasLLMCPUSet;
    CPU,LastCPU,WordIndex,Count:TPasLLMInt32;
    Bit:TPasLLMPtrUInt;
    Size:TPasLLMSizeUInt;
    Groups:TStringList;
    Siblings:string;
begin

 // Read the calling thread's affinity, including CPU IDs beyond the first machine word.
 LastCPU:=StrToInt(ReadCPUAttribute('kernel_max'));
 SetLength(Allowed,(LastCPU div BitsPerWord)+1);
 Size:=length(Allowed)*SizeOf(TPasLLMPtrUInt);
 if sched_getaffinity(0,Size,@Allowed[0])<>0 then begin
  raise EInOutError.Create('Could not read the inference thread CPU affinity');
 end;

 // The sibling list identifies a core across sockets, even when its first CPU is unavailable.
 SetLength(Selected,length(Allowed));
 Groups:=TStringList.Create;
 try
  Groups.Sorted:=true;
  for CPU:=0 to LastCPU do begin
   WordIndex:=CPU div BitsPerWord;
   Bit:=TPasLLMPtrUInt(1) shl (CPU mod BitsPerWord);
   if (Allowed[WordIndex] and Bit)<>0 then begin
    Siblings:=ReadCPUAttribute('cpu'+IntToStr(CPU)+'/topology/thread_siblings_list');
    if Siblings='' then begin
     raise EInOutError.Create('Missing CPU sibling information for CPU '+IntToStr(CPU));
    end;
    if Groups.IndexOf(Siblings)<0 then begin
     Groups.Add(Siblings);
     Selected[WordIndex]:=Selected[WordIndex] or Bit;
    end;
   end;
  end;
  Count:=Groups.Count;
 finally
  FreeAndNil(Groups);
 end;

 // Each worker inherits the selected CPUs. Restore the caller before handing the pool to the host.
 if (Count=0) or (sched_setaffinity(0,Size,@Selected[0])<>0) then begin
  raise EInOutError.Create('Could not select the physical CPUs for inference');
 end;
 result:=nil;
 try
  result:=TPasMP.Create(Count,-1,-1,0,false,true,true);
 finally
  if sched_setaffinity(0,Size,@Allowed[0])<>0 then begin
   FreeAndNil(result);
   raise EInOutError.Create('Could not restore the calling thread CPU affinity');
  end;
 end;

end;
{$endif}

// Only an explicitly requested private pool belongs to the caller.
function TPasLLMApplicationOptions.AcquireWorkerPool(out aOwnedPool:TPasMP):TPasMP;
var Name:TPasLLMUTF8String;
begin

 aOwnedPool:=nil;
 Name:=LowerCase(Trim(CPUCores));
 if (Name='') or (Name='default') then begin
  result:=TPasMP.CreateGlobalInstance;
  exit;
 end;
 if Name<>'physical' then begin
  raise EArgumentException.Create('CPU cores must be default or physical');
 end;

 {$ifdef linux}
 aOwnedPool:=CreatePhysicalCorePool;
 result:=aOwnedPool;
 {$else}
 raise EArgumentException.Create('Physical CPU core selection requires Linux');
 {$endif}

end;

// Apply the requested device placement to the inference instance.
procedure TPasLLMApplicationOptions.Apply(const aInstance:TPasLLM);
var Name:TPasLLMUTF8String;
    Count:TPasLLMInt32;
begin

 Name:=LowerCase(Trim(Backend));

 if (Name='cpu') or (Name='') then begin
  aInstance.BackendType:=TPasLLMBackendType.CPU;
 end else if Name='vulkan' then begin
  aInstance.BackendType:=TPasLLMBackendType.Vulkan;
 end else if Name='metal' then begin
  {$if defined(darwin) or defined(macos)}
  aInstance.BackendType:=TPasLLMBackendType.Metal;
  {$else}
  raise EArgumentException.Create('Metal requires macOS');
  {$ifend}
 end else begin
  raise EArgumentException.Create('Unknown inference backend '+Name);
 end;

 // Offload a suffix of the transformer blocks, using the placement rules of the graph backend.
 Name:=LowerCase(Trim(DeviceLayers));

 if (Name='all') or (Name='') then begin
  Count:=TPasLLMOffload.AllLayers;
 end else if Name='half' then begin
  Count:=TPasLLMOffload.HalfLayers;
 end else if (not TryStrToInt(Name,Count)) or (Count<0) then begin
  raise EArgumentException.Create('Device layers must be all, half or a nonnegative count');
 end;

 aInstance.DeviceLayers:=Count;
 aInstance.VulkanDevice:=VulkanDevice;
 aInstance.VisionProjector:=VisionProjector;

 // Select the activation precision independently of the worker pool and device placement.
 Name:=LowerCase(Trim(CPUActivations));
 if (Name='') or (Name='q8_k') then begin
  aInstance.CPUQ8KActivations:=true;
 end else if Name='f32' then begin
  aInstance.CPUQ8KActivations:=false;
 end else begin
  raise EArgumentException.Create('CPU activations must be f32 or q8_k');
 end;

 Name:=LowerCase(Trim(LanguagePlacement));
 if (Name='layers') or (Name='') then begin
  aInstance.LanguagePlacement:=TPasLLMLanguagePlacement.Layers;
 end else if Name='tiered' then begin
  aInstance.LanguagePlacement:=TPasLLMLanguagePlacement.Tiered;
 end else begin
  raise EArgumentException.Create('Language placement must be layers or tiered');
 end;
 if ExpertCacheMiB<>'' then begin
  if (not TryStrToInt(ExpertCacheMiB,Count)) or (Count<0) then begin
   raise EArgumentException.Create('Expert cache size must be a nonnegative MiB count');
  end;
  aInstance.ExpertCacheMiB:=Count;
 end;
 if SameText(DenseCacheMiB,'auto') then begin
  aInstance.DenseCacheMiB:=-1;
 end else if DenseCacheMiB<>'' then begin
  if (not TryStrToInt(DenseCacheMiB,Count)) or (Count<0) then begin
   raise EArgumentException.Create('Dense cache size must be a nonnegative MiB count');
  end;
  aInstance.DenseCacheMiB:=Count;
 end;

end;

function PasLLMModelSourceExists(const aPath:TPasLLMUTF8String):boolean;
begin
 result:=FileExists(aPath) or TPasLLMHuggingFaceConverter.IsModelDirectory(aPath);
end;

// Offer only the first file of a complete GGUF set and keep image projectors out of the list.
function IsDesktopModelSource(const aPath:TPasLLMUTF8String):boolean;
var Name,Stem,Suffix:TPasLLMUTF8String;
    Count,Index:TPasLLMInt32;
    Entry:TSearchRec;
begin

 if DirectoryExists(aPath) then begin
  result:=false;
  if TPasLLMHuggingFaceConverter.IsModelDirectory(aPath) then begin
   if FindFirst(IncludeTrailingPathDelimiter(aPath)+'*.safetensors',faAnyFile and not faDirectory,Entry)=0 then begin
    FindClose(Entry);
    result:=true;
   end;
  end;
  exit;
 end;

 result:=false;
 if not FileExists(aPath) then begin
  exit;
 end;

 Name:=ExtractFileName(aPath);
 if SameText(ExtractFileExt(Name),'.safetensors') then begin
  result:=true;
  exit;
 end;
 if (not SameText(ExtractFileExt(Name),'.gguf')) or SameText(copy(Name,1,6),'mmproj') then begin
  exit;
 end;

 // The shard number and total occupy the final fifteen characters of the stem.
 Stem:=ChangeFileExt(aPath,'');
 Suffix:=copy(Stem,length(Stem)-14,15);
 if (length(Suffix)=15) and (Suffix[1]='-') and (copy(Suffix,7,4)='-of-') then begin

  for Index:=2 to 15 do begin
   if ((Index<=6) or (Index>=11)) and (not (Suffix[Index] in ['0'..'9'])) then begin
    result:=true;
    exit;
   end;
  end;

  Count:=StrToInt(copy(Suffix,11,5));
  if (copy(Suffix,2,5)<>'00001') or (Count<1) then begin
   exit;
  end;

  SetLength(Stem,length(Stem)-15);
  for Index:=2 to Count do begin
   if not FileExists(Stem+Format('-%.5d-of-%.5d',[Index,Count])+ExtractFileExt(Name)) then begin
    exit;
   end;
  end;

 end;

 result:=true;

end;

// Read display names and their checkpoint paths from the optional sidecar of this model directory.
procedure LoadExternalModels(const aDirectory:TPasLLMUTF8String;const aEntries:TStringList);
var FileName:TPasLLMUTF8String;
begin
 aEntries.CaseSensitive:=true;
 FileName:=ExcludeTrailingPathDelimiter(aDirectory)+'.paths';
 if FileExists(FileName) then begin
  aEntries.LoadFromFile(FileName,TEncoding.UTF8);
 end;
end;

function ExternalModelPath(const aDirectory,aValue:TPasLLMUTF8String):TPasLLMUTF8String;
begin
 result:=Trim(aValue);
 if (result<>'') and (not IsPathDelimiter(result,1)) and (ExtractFileDrive(result)='') then begin
  result:=ExpandFileName(ExtractFilePath(ExcludeTrailingPathDelimiter(aDirectory))+result);
 end;
end;

// Keep existing filenames and saved session IDs valid when external entries are added.
function PasLLMResolveModelSource(const aDirectory,aName:TPasLLMUTF8String):TPasLLMUTF8String;
var Entries:TStringList;
    Index:TPasLLMInt32;
begin

 result:=IncludeTrailingPathDelimiter(aDirectory)+aName;
 if (aName='') or IsDesktopModelSource(result) then begin
  exit;
 end;

 Entries:=TStringList.Create;
 try
  LoadExternalModels(aDirectory,Entries);
  Index:=Entries.IndexOfName(aName);
  if Index>=0 then begin
   result:=ExternalModelPath(aDirectory,Entries.ValueFromIndex[Index]);
  end;
 finally
  FreeAndNil(Entries);
 end;

end;

// Keep local models first so registering an external checkpoint preserves the initial selection.
function PasLLMModelSources(const aDirectory:TPasLLMUTF8String):TPasLLMUTF8StringDynamicArray;
var Files,Entries:TStringList;
    Entry:TSearchRec;
    Directory,Name:TPasLLMUTF8String;
    Index:TPasLLMInt32;
begin

 result:=nil;
 Directory:=IncludeTrailingPathDelimiter(aDirectory);
 Files:=TStringList.Create;

 try

  Files.Sorted:=true;
  Files.CaseSensitive:=true;

  if FindFirst(Directory+'*',faAnyFile,Entry)=0 then begin
   try
    repeat

     if (Entry.Name='.') or (Entry.Name='..') then begin
      continue;
     end;

     if IsDesktopModelSource(Directory+Entry.Name) then begin
      Files.Add(Entry.Name);
     end;

    until FindNext(Entry)<>0;
   finally
    FindClose(Entry);
   end;
  end;

  // Append named external sources in catalog order. A local filename takes precedence.
  Files.Sorted:=false;
  Entries:=TStringList.Create;
  try
   LoadExternalModels(Directory,Entries);
   for Index:=0 to Entries.Count-1 do begin
    Name:=Entries.Names[Index];
    if (Name<>'') and (Name[1]<>'#') and (Entries.IndexOfName(Name)=Index) and (Files.IndexOf(Name)<0) then begin
     if IsDesktopModelSource(ExternalModelPath(Directory,Entries.ValueFromIndex[Index])) then begin
      Files.Add(Name);
     end;
    end;
   end;
  finally
   FreeAndNil(Entries);
  end;

  // Return the same identifiers used in the model selector and saved conversations.
  SetLength(result,Files.Count);

  for Index:=0 to Files.Count-1 do begin
   result[Index]:=Files[Index];
  end;

 finally
  FreeAndNil(Files);
 end;

end;

end.
